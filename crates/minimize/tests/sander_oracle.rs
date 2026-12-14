//! Live `sander` oracle for per-atom analytical forces and energy minimization
//! (`issue #77`, part of `#74`).
//!
//! Covers:
//! 1. Per-atom analytical forces `(Fx, Fy, Fz)` from
//!    [`ForceContext::compute_forces`] against `sander`'s
//!    `&debugf do_debugf=1, dumpfrc=1, /` (`forcedump.dat`) for:
//!    - Vacuum non-periodic systems (`ff19sb_peptide`, `gaff2_ligand`).
//!    - Periodic PME (`solvated_peptide`, verifying solute atoms atom-for-atom
//!      and OPC water net molecular forces).
//!    - Harmonic positional restraints (`ntr=1, restraint_wt=10.0`).
//! 2. Energy minimization parity (`rst-minimize` vs `sander` `imin=1`) on
//!    clashing structures (`gaff2_ligand` and `ff19sb_peptide`), asserting
//!    comparable final energies, low RMS gradient (`drms`), and preserved
//!    stereochemistry (zero L/D chirality inversions and zero cis/trans
//!    peptide-bond flips).
//!
//! Live `sander` tests skip cleanly when `sander` is not on `PATH`, unless
//! `RST_REQUIRE_AMBERTOOLS` is set (CI sets it so tests can never silently skip).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use rst_core::amber::inpcrd::{parse_inpcrd, write_inpcrd, Inpcrd};
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::mol2::parse_mol2_file;
use rst_core::pdb::parse_pdb;
use rst_core::topology::Topology;
use rst_minimize::config::MinimizeConfig;
use rst_minimize::force::{ForceContext, ForceOptions};
use rst_minimize::minimizer::minimize;
use rst_minimize::restraints::PositionalRestraints;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tleap/tests/fixtures")
}

/// Look up `sander` on `PATH`, or return `None` (skip) unless
/// `RST_REQUIRE_AMBERTOOLS` is set.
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

/// Look up `tleap` on `PATH`, or return `None` (skip) unless
/// `RST_REQUIRE_AMBERTOOLS` is set.
fn tleap() -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("tleap"))
            .find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but tleap is not on PATH"
        );
        eprintln!("skipping: tleap not on PATH (AmberTools not installed)");
    }
    found
}

/// Scratch directory cleaned up automatically when dropped.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rst_minimize_sander_oracle_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Project 4-point water extra points (`EPW`) onto their exact bisector frame,
/// matching `sander`'s `init_extra_pts` step.
fn project_water_extra_points(topology: &Topology, coords: &mut [[f64; 3]]) {
    let bond_types = topology.bond_types();
    let z = topology.atomic_numbers();
    let masses = topology.masses();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); topology.n_atoms()];
    for b in topology.bonds() {
        adj[b.i].push(b.j);
        adj[b.j].push(b.i);
    }
    for b in topology.bonds() {
        let (o_idx, ep_idx) = if z[b.j] == 0 && masses[b.j] == 0.0 {
            (b.i, b.j)
        } else if z[b.i] == 0 && masses[b.i] == 0.0 {
            (b.j, b.i)
        } else {
            continue;
        };
        let r0 = bond_types[b.ty].r0;
        let hs: Vec<usize> = adj[o_idx]
            .iter()
            .copied()
            .filter(|&nb| nb != ep_idx && z[nb] == 1)
            .collect();
        if hs.len() == 2 {
            let o = coords[o_idx];
            let h1 = coords[hs[0]];
            let h2 = coords[hs[1]];
            let bx = (h1[0] - o[0]) + (h2[0] - o[0]);
            let by = (h1[1] - o[1]) + (h2[1] - o[1]);
            let bz = (h1[2] - o[2]) + (h2[2] - o[2]);
            let norm = (bx * bx + by * by + bz * bz).sqrt();
            if norm > 1e-12 {
                let s = r0 / norm;
                coords[ep_idx] = [o[0] + bx * s, o[1] + by * s, o[2] + bz * s];
            }
        }
    }
}

/// Parse AMBER `sander` `forcedump.dat` written by `&debugf do_debugf=1, dumpfrc=1, /`.
///
/// Format written by `sander`'s `debug.F90`:
/// - Line 1: `natom`
/// - `natom` lines of coordinates, followed by labeled sections (`START of Energies`,
///   `START of VIRIALS`, `2 Total Force`, `3 Bond Force`, ...).
/// - Under `Total Force`, `natom` lines of total per-atom forces `(Fx, Fy, Fz)`
///   in kcal/(mol·Å).
fn parse_forcedump(text: &str, expected_atoms: usize) -> Result<Vec<[f64; 3]>, String> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let header = lines
        .next()
        .ok_or_else(|| "empty forcedump.dat".to_string())?;
    let n_atoms: usize = header
        .split_whitespace()
        .next()
        .ok_or_else(|| "missing natom header in forcedump.dat".to_string())?
        .parse()
        .map_err(|e| format!("bad natom header {header:?}: {e}"))?;
    if n_atoms != expected_atoms {
        return Err(format!(
            "forcedump.dat natom={n_atoms}, expected {expected_atoms}"
        ));
    }

    // Advance to the labeled `Total Force` section.
    let found_section = lines.any(|l| l.contains("Total Force"));
    if !found_section {
        return Err("forcedump.dat missing 'Total Force' section header".to_string());
    }

    let mut forces = Vec::with_capacity(n_atoms);
    for atom in 0..n_atoms {
        let line = lines
            .next()
            .ok_or_else(|| format!("forcedump.dat truncated in forces at atom {atom}/{n_atoms}"))?;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 {
            return Err(format!(
                "forcedump.dat force atom {atom} has < 3 floats: {line:?}"
            ));
        }
        let mut f = [0.0f64; 3];
        for dim in 0..3 {
            let normalized = parts[dim].replace(['D', 'd'], "E");
            f[dim] = normalized
                .parse::<f64>()
                .map_err(|e| format!("bad float at atom {atom} dim {dim}: {e}"))?;
            if !f[dim].is_finite() {
                return Err(format!("non-finite force at atom {atom} dim {dim}"));
            }
        }
        forces.push(f);
    }
    Ok(forces)
}

/// Run `sander` with `&debugf do_debugf=1, dumpfrc=1, /` and return per-atom
/// forces from `forcedump.dat`.
fn run_sander_forcedump(
    sander_bin: &Path,
    work_dir: &Path,
    prmtop: &Path,
    inpcrd: &Path,
    refc: Option<&Path>,
    cntrl: &str,
) -> Vec<[f64; 3]> {
    let mdin = work_dir.join("debugf.in");
    std::fs::write(
        &mdin,
        format!("force dump\n &cntrl\n  {cntrl},\n /\n &debugf\n  do_debugf=1, dumpfrc=1,\n /\n"),
    )
    .expect("write debugf.in");

    let mut cmd = Command::new(sander_bin);
    cmd.current_dir(work_dir)
        .args(["-O", "-i"])
        .arg(&mdin)
        .arg("-p")
        .arg(prmtop)
        .arg("-c")
        .arg(inpcrd)
        .args(["-o", "mdout"]);
    if let Some(ref_path) = refc {
        cmd.arg("-ref").arg(ref_path);
    }

    let output = cmd.output().expect("spawn sander");
    if !output.status.success() {
        let mdout = std::fs::read_to_string(work_dir.join("mdout")).unwrap_or_default();
        panic!(
            "sander forcedump failed (status {}):\nstderr:\n{}\nmdout tail:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
            mdout
                .lines()
                .rev()
                .take(30)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }

    let dump_text =
        std::fs::read_to_string(work_dir.join("forcedump.dat")).expect("read sander forcedump.dat");
    let expected = parse_inpcrd(inpcrd).expect("parse inpcrd").n_atoms();
    parse_forcedump(&dump_text, expected).expect("parse forcedump.dat")
}

/// Run `sander` minimization (`imin=1`) and return the minimized coordinates
/// (`min.rst7`).
fn run_sander_minimize(
    sander_bin: &Path,
    work_dir: &Path,
    prmtop: &Path,
    inpcrd: &Path,
    cntrl: &str,
) -> Inpcrd {
    let mdin = work_dir.join("min.in");
    std::fs::write(&mdin, format!("minimization\n &cntrl\n  {cntrl},\n /\n"))
        .expect("write min.in");

    let rst7 = work_dir.join("min.rst7");
    let output = Command::new(sander_bin)
        .current_dir(work_dir)
        .args(["-O", "-i"])
        .arg(&mdin)
        .arg("-p")
        .arg(prmtop)
        .arg("-c")
        .arg(inpcrd)
        .args(["-o", "min.out", "-r"])
        .arg(&rst7)
        .output()
        .expect("spawn sander");

    if !output.status.success() {
        let mdout = std::fs::read_to_string(work_dir.join("min.out")).unwrap_or_default();
        panic!(
            "sander minimization failed (status {}):\nstderr:\n{}\nmdout tail:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
            mdout
                .lines()
                .rev()
                .take(30)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }

    parse_inpcrd(&rst7).expect("parse sander min.rst7")
}

fn load_pdb_fixture(name: &str) -> (PathBuf, Topology, Vec<[f64; 3]>, Option<[f64; 3]>) {
    let dir = fixtures_dir().join(name);
    let prmtop_path = dir.join("reference.prmtop");
    let top = parse_prmtop(&prmtop_path).expect("parse reference.prmtop");
    let pdb_path = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("pdb"))
        .unwrap_or_else(|| panic!("{name}: missing .pdb"));
    let pdb_text = std::fs::read_to_string(&pdb_path).expect("read fixture pdb");
    let pdb = parse_pdb(&pdb_text).expect("parse fixture pdb");
    let coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
    let box_dims = pdb.unit_cell.map(|c| [c.a, c.b, c.c]);
    assert_eq!(coords.len(), top.n_atoms());
    (prmtop_path, top, coords, box_dims)
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Signed tetrahedral volume `(N - CA) . ((C - CA) x (CB - CA))` in A^3.
/// Preserving sign across minimization guarantees no L/D chirality inversion.
fn chiral_volume(n: [f64; 3], ca: [f64; 3], c: [f64; 3], cb: [f64; 3]) -> f64 {
    dot(sub(n, ca), cross(sub(c, ca), sub(cb, ca)))
}

/// IUPAC dihedral angle in degrees in `(-180, 180]`.
fn dihedral_deg(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> f64 {
    let b0 = sub(p0, p1);
    let b1 = sub(p2, p1);
    let b2 = sub(p3, p2);
    let b1_norm = dot(b1, b1).sqrt();
    let b1_hat = [b1[0] / b1_norm, b1[1] / b1_norm, b1[2] / b1_norm];
    let v = sub(
        b0,
        [
            b1_hat[0] * dot(b0, b1_hat),
            b1_hat[1] * dot(b0, b1_hat),
            b1_hat[2] * dot(b0, b1_hat),
        ],
    );
    let w = sub(
        b2,
        [
            b1_hat[0] * dot(b2, b1_hat),
            b1_hat[1] * dot(b2, b1_hat),
            b1_hat[2] * dot(b2, b1_hat),
        ],
    );
    let x = dot(v, w);
    let y = dot(cross(b1_hat, v), w);
    y.atan2(x).to_degrees()
}

fn find_residue_atom(top: &Topology, res_idx: usize, atom_name: &str) -> Option<usize> {
    let range = top.residue_range(res_idx);
    let names = top.atom_names();
    range.into_iter().find(|&i| names[i].trim() == atom_name)
}

fn rms_gradient(forces: &[[f64; 3]]) -> f64 {
    let sum_sq: f64 = forces
        .iter()
        .map(|f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
        .sum();
    (sum_sq / (3.0 * forces.len() as f64)).sqrt()
}

fn write_flat_forces_array(out: &mut String, vecs: &[[f64; 3]]) {
    out.push('[');
    for (i, f) in vecs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{},{},{}", f[0], f[1], f[2]);
    }
    out.push(']');
}

fn export_forces_json(filename: &str, label: &str, rst: &[[f64; 3]], sander: &[[f64; 3]]) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");

    let mut out = format!("{{\n  \"label\": {label:?},\n  \"rst\": ");
    write_flat_forces_array(&mut out, rst);
    out.push_str(",\n  \"sander\": ");
    write_flat_forces_array(&mut out, sander);
    out.push_str("\n}\n");
    std::fs::write(dir.join(filename), out).expect("write forces validation JSON");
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

/// Parse `sander`'s internal compute timer from `mdout` (`|    Runmd Time` in seconds,
/// falling back to `Force time` if absent) and convert to milliseconds.
fn parse_sander_kernel_ms(mdout: &str) -> Option<f64> {
    parse_sander_timer_ms(mdout, "Runmd Time")
        .or_else(|| parse_sander_timer_ms(mdout, "Force time"))
}

fn export_timing_json(
    filename: &str,
    label: &str,
    n_atoms: usize,
    rst_ms: f64,
    amber_ms: f64,
    amber_kernel_ms: Option<f64>,
) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");

    let kernel_str = match amber_kernel_ms {
        Some(v) if v.is_finite() => format!("{v:.3}"),
        _ => "null".to_string(),
    };
    let json = format!(
        "{{\n  \"label\": {label:?},\n  \"n_atoms\": {n_atoms},\n  \"rst_ms\": {rst_ms:.3},\n  \"amber_ms\": {amber_ms:.3},\n  \"amber_kernel_ms\": {kernel_str}\n}}\n"
    );
    std::fs::write(dir.join(filename), json).expect("write timing JSON");
}

fn assert_forces_match(
    label: &str,
    got: &[[f64; 3]],
    want: &[[f64; 3]],
    abs_tol: f64,
    rel_tol: f64,
) {
    assert_eq!(got.len(), want.len(), "{label}: atom count mismatch");
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut failures = Vec::new();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        for dim in 0..3 {
            let diff = (g[dim] - w[dim]).abs();
            let scale = g[dim].abs().max(w[dim].abs());
            let tol = abs_tol + rel_tol * scale;
            max_abs = max_abs.max(diff);
            if scale > 1.0 {
                max_rel = max_rel.max(diff / scale);
            }
            if diff > tol && failures.len() < 10 {
                failures.push(format!(
                    "atom {i} dim {dim}: got {:.6}, sander {:.6} (diff {diff:.6} > tol {tol:.6})",
                    g[dim], w[dim]
                ));
            }
        }
    }
    eprintln!("{label}: max_abs_err={max_abs:.6} kcal/(mol*A), max_rel_err={max_rel:.6e}");
    assert!(
        failures.is_empty(),
        "{label}: force mismatches (showing up to 10):\n{}",
        failures.join("\n")
    );
}

// ============================================================================
// Pure unit tests (run without AmberTools)
// ============================================================================

#[test]
fn parse_sander_kernel_ms_reads_runmd_and_fallback() {
    let sample_runmd = "\
|    Setup wallclock           0 seconds
|    Runmd Time                 0.02 (32.68% of Total)
|    Force time                 0.01 (16.34% of Total)
";
    assert!((parse_sander_kernel_ms(sample_runmd).unwrap() - 20.0).abs() < 1e-9);

    let sample_force_only = "|    Force time                 0.05 (50.00% of Total)\n";
    assert!((parse_sander_kernel_ms(sample_force_only).unwrap() - 50.0).abs() < 1e-9);
    assert!(parse_sander_kernel_ms("no timers").is_none());
}

#[test]
fn parse_forcedump_reads_fortran_scientific_format() {
    let sample = "\
         2
  0.200000000000000E+01  0.100000000000000E+01  0.000000000000000E+00
  0.200000000000000E+01  0.209000000000000E+01  0.000000000000000E+00
  0 START of Energies
  1 START of VIRIALS
  2 Total Force
  0.123456789012345E+02 -0.250000000000000D+01  0.000000000000000E+00
 -0.123456789012345E+02  0.250000000000000E+01 -0.100000000000000E-03
  3 Bond Force
";
    let f = parse_forcedump(sample, 2).expect("parse sample forcedump");
    assert!((f[0][0] - 12.3456789012345).abs() < 1e-12);
    assert!((f[0][1] + 2.5).abs() < 1e-12);
    assert!((f[1][2] + 1e-4).abs() < 1e-12);
}

#[test]
fn stereochemistry_helpers_detect_chirality_and_trans_amide() {
    let (_, top, coords, _) = load_pdb_fixture("ff19sb_peptide");
    let mut chiral_count = 0;
    for r in 0..top.n_residues() {
        if let (Some(n), Some(ca), Some(c), Some(cb)) = (
            find_residue_atom(&top, r, "N"),
            find_residue_atom(&top, r, "CA"),
            find_residue_atom(&top, r, "C"),
            find_residue_atom(&top, r, "CB"),
        ) {
            let v = chiral_volume(coords[n], coords[ca], coords[c], coords[cb]);
            assert!(v.abs() > 1.0, "residue {r} CA should be non-planar: {v}");
            chiral_count += 1;
        }
    }
    assert_eq!(chiral_count, 6, "ff19sb_peptide has 6 L-amino acids");

    let mut amide_count = 0;
    for r in 0..top.n_residues().saturating_sub(1) {
        if let (Some(ca1), Some(c1), Some(n2), Some(ca2)) = (
            find_residue_atom(&top, r, "CA"),
            find_residue_atom(&top, r, "C"),
            find_residue_atom(&top, r + 1, "N"),
            find_residue_atom(&top, r + 1, "CA"),
        ) {
            let omega = dihedral_deg(coords[ca1], coords[c1], coords[n2], coords[ca2]);
            assert!(
                omega.abs() > 150.0,
                "peptide bond {r}->{} should start trans, got omega={omega:.1} deg",
                r + 1
            );
            amide_count += 1;
        }
    }
    assert_eq!(
        amide_count, 5,
        "ff19sb_peptide has 5 internal CA-C-N-CA amides"
    );
}

// ============================================================================
// Part 2: Live sander per-atom analytical force validation
// ============================================================================

#[test]
fn sander_forces_vacuum_ff19sb_peptide() {
    let Some(sander_bin) = sander() else {
        return;
    };
    let (prmtop_path, top, coords, _) = load_pdb_fixture("ff19sb_peptide");
    let scratch = ScratchDir::new("forces_vac_peptide");
    let inpcrd_path = scratch.path().join("in.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "ff19sb_peptide".into(),
            positions: coords.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        &inpcrd_path,
    )
    .expect("write inpcrd");

    let want = run_sander_forcedump(
        &sander_bin,
        scratch.path(),
        &prmtop_path,
        &inpcrd_path,
        None,
        "imin=1, maxcyc=1, ntb=0, cut=999.0, igb=0, ntpr=1",
    );

    let mut ctx = ForceContext::new(&top, &coords, None, 999.0);
    let mut got = vec![[0.0; 3]; coords.len()];
    ctx.compute_forces(&top, &coords, &mut got);

    export_forces_json(
        "mm_forces_vacuum_peptide.json",
        "vacuum ff19sb_peptide",
        &got,
        &want,
    );
    assert_forces_match("vacuum ff19sb_peptide", &got, &want, 1e-3, 1e-5);
}

#[test]
fn sander_forces_vacuum_gaff2_ligand() {
    let Some(sander_bin) = sander() else {
        return;
    };
    let dir = fixtures_dir().join("gaff2_ligand");
    let prmtop_path = dir.join("reference.prmtop");
    let top = parse_prmtop(&prmtop_path).expect("parse reference.prmtop");
    let mol = parse_mol2_file(&dir.join("aspirin.mol2")).expect("parse aspirin.mol2");
    let coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position).collect();

    let scratch = ScratchDir::new("forces_vac_gaff2");
    let inpcrd_path = scratch.path().join("in.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "gaff2_ligand".into(),
            positions: coords.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        &inpcrd_path,
    )
    .expect("write inpcrd");

    let want = run_sander_forcedump(
        &sander_bin,
        scratch.path(),
        &prmtop_path,
        &inpcrd_path,
        None,
        "imin=1, maxcyc=1, ntb=0, cut=999.0, igb=0, ntpr=1",
    );

    let mut ctx = ForceContext::new(&top, &coords, None, 999.0);
    let mut got = vec![[0.0; 3]; coords.len()];
    ctx.compute_forces(&top, &coords, &mut got);

    export_forces_json(
        "mm_forces_vacuum_ligand.json",
        "vacuum gaff2_ligand",
        &got,
        &want,
    );
    assert_forces_match("vacuum gaff2_ligand", &got, &want, 1e-3, 1e-5);
}

#[test]
fn sander_forces_periodic_pme_solvated_peptide() {
    let Some(sander_bin) = sander() else {
        return;
    };
    let (prmtop_path, top, mut coords, box_dims) = load_pdb_fixture("solvated_peptide");
    let box_dims = box_dims.expect("solvated_peptide has CRYST1");
    project_water_extra_points(&top, &mut coords);

    let scratch = ScratchDir::new("forces_pme_solvated");
    let inpcrd_path = scratch.path().join("in.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "solvated_peptide".into(),
            positions: coords.clone(),
            box_dimensions: Some(box_dims),
            box_angles: Some([90.0, 90.0, 90.0]),
        },
        &inpcrd_path,
    )
    .expect("write inpcrd");

    let want = run_sander_forcedump(
        &sander_bin,
        scratch.path(),
        &prmtop_path,
        &inpcrd_path,
        None,
        "imin=1, maxcyc=1, ntb=1, cut=7.0, ntpr=1",
    );

    let mut ctx = ForceContext::new(&top, &coords, Some(box_dims), 7.0);
    let mut got = vec![[0.0; 3]; coords.len()];
    ctx.compute_forces(&top, &coords, &mut got);

    // Compare non-water (solute + ion) atoms atom-for-atom.
    // (For 4-point OPC water, sander redistributes EPW forces onto O/H1/H2;
    // those are checked by net molecular force below.)
    let res_names = top.residue_labels();
    let mut solute_got = Vec::new();
    let mut solute_want = Vec::new();
    let mut water_net_got = Vec::new();
    let mut water_net_want = Vec::new();
    for (r, res_name) in res_names.iter().enumerate() {
        let range = top.residue_range(r);
        if res_name.trim() == "WAT" {
            let mut fg = [0.0; 3];
            let mut fw = [0.0; 3];
            for i in range {
                for d in 0..3 {
                    fg[d] += got[i][d];
                    fw[d] += want[i][d];
                }
            }
            water_net_got.push(fg);
            water_net_want.push(fw);
        } else {
            for i in range {
                solute_got.push(got[i]);
                solute_want.push(want[i]);
            }
        }
    }
    assert!(
        solute_got.len() > 50,
        "expected solute atoms in solvated_peptide"
    );
    assert!(
        water_net_got.len() > 100,
        "expected OPC water molecules in solvated_peptide"
    );

    let mut combined_got = solute_got.clone();
    combined_got.extend_from_slice(&water_net_got);
    let mut combined_want = solute_want.clone();
    combined_want.extend_from_slice(&water_net_want);
    export_forces_json(
        "mm_forces_pme.json",
        "periodic PME solvated_peptide",
        &combined_got,
        &combined_want,
    );

    // At cut=7.0, PME 1.0 A grid B-spline aliasing introduces small O(0.1-0.5)
    // kcal/(mol*A) force differences relative to sander's PME grid.
    assert_forces_match(
        "periodic PME solvated_peptide (solute atoms)",
        &solute_got,
        &solute_want,
        1.0,
        5e-3,
    );
    assert_forces_match(
        "periodic PME solvated_peptide (OPC water net forces)",
        &water_net_got,
        &water_net_want,
        1.0,
        5e-3,
    );
}

#[test]
fn sander_forces_harmonic_restraints_ntr1() {
    let Some(sander_bin) = sander() else {
        return;
    };
    let (prmtop_path, top, ref_coords, _) = load_pdb_fixture("ff19sb_peptide");

    // Perturb coordinates smoothly so every restrained atom has a non-zero
    // harmonic restoring force F = -2k * (r - r_ref).
    let cur_coords: Vec<[f64; 3]> = ref_coords
        .iter()
        .enumerate()
        .map(|(i, c)| {
            [
                c[0] + 0.15 * ((i as f64) * 0.7 + 0.2).sin(),
                c[1] + 0.15 * ((i as f64) * 1.1 + 0.5).cos(),
                c[2] + 0.15 * ((i as f64) * 1.3 + 0.9).sin(),
            ]
        })
        .collect();

    let scratch = ScratchDir::new("forces_restraints_ntr1");
    let ref_inpcrd = scratch.path().join("ref.inpcrd");
    let cur_inpcrd = scratch.path().join("cur.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "ref".into(),
            positions: ref_coords.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        &ref_inpcrd,
    )
    .expect("write ref.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "cur".into(),
            positions: cur_coords.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        &cur_inpcrd,
    )
    .expect("write cur.inpcrd");

    // Read back exact 7-decimal inpcrd coords so sander and ForceContext see
    // bit-identical positions.
    let ref_exact = parse_inpcrd(&ref_inpcrd).expect("re-read ref").positions;
    let cur_exact = parse_inpcrd(&cur_inpcrd).expect("re-read cur").positions;

    let k = 10.0;
    let want = run_sander_forcedump(
        &sander_bin,
        scratch.path(),
        &prmtop_path,
        &cur_inpcrd,
        Some(&ref_inpcrd),
        "imin=1, maxcyc=1, ntb=0, cut=999.0, igb=0, ntpr=1, ntr=1, restraint_wt=10.0, restraintmask='@N,CA,C,O'",
    );

    let names = top.atom_names();
    let restrained_indices: Vec<usize> = (0..top.n_atoms())
        .filter(|&i| matches!(names[i].trim(), "N" | "CA" | "C" | "O"))
        .collect();
    assert!(
        restrained_indices.len() >= 20,
        "expected backbone atoms in ff19sb_peptide"
    );
    let restrained_refs: Vec<[f64; 3]> = restrained_indices.iter().map(|&i| ref_exact[i]).collect();
    let restraints = PositionalRestraints::new(restrained_indices, restrained_refs, k);

    let mut ctx = ForceContext::with_restraints(&top, &cur_exact, None, 999.0, Some(restraints));
    let mut got = vec![[0.0; 3]; cur_exact.len()];
    let e = ctx.compute_forces(&top, &cur_exact, &mut got);
    assert!(
        e.restraint > 1.0,
        "expected non-trivial restraint energy, got {}",
        e.restraint
    );

    export_forces_json(
        "mm_forces_restrained.json",
        "vacuum ff19sb_peptide (ntr=1)",
        &got,
        &want,
    );
    assert_forces_match(
        "vacuum ff19sb_peptide with ntr=1 restraints",
        &got,
        &want,
        1e-3,
        1e-5,
    );
}

// ============================================================================
// Part 3: Live sander minimization parity (imin=1)
// ============================================================================

/// Parse `(nstep, energy, rms)` points from `sander`'s `min.out`.
fn parse_sander_min_curve(mdout: &str) -> Vec<(usize, f64, f64)> {
    let mut points = Vec::new();
    let lines: Vec<&str> = mdout.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with("NSTEP") && trimmed.contains("ENERGY") && trimmed.contains("RMS") {
            if let Some(next) = lines.get(i + 1) {
                let toks: Vec<&str> = next.split_whitespace().collect();
                if toks.len() >= 3 {
                    if let (Ok(step), Ok(energy), Ok(rms)) = (
                        toks[0].parse::<usize>(),
                        toks[1].parse::<f64>(),
                        toks[2].parse::<f64>(),
                    ) {
                        if points.last().map(|&(s, _, _)| s) != Some(step) {
                            points.push((step, energy, rms));
                        }
                    }
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    points
}

/// Export minimization convergence curves when `RST_VALIDATION_OUT` is set.
#[allow(clippy::too_many_arguments)]
fn export_minimization_json(
    filename: &str,
    label: &str,
    top: &Topology,
    start_coords: &[[f64; 3]],
    cfg: &MinimizeConfig,
    initial_energy: f64,
    initial_rms: f64,
    rst_final_energy: f64,
    rst_final_rms: f64,
    rst_cycles: usize,
    sander_mdout_path: &Path,
    sander_final_energy: f64,
    sander_final_rms: f64,
    n_chiral: usize,
    n_amides: usize,
) {
    let Some(out_dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let out_dir = PathBuf::from(out_dir);
    std::fs::create_dir_all(&out_dir).expect("create RST_VALIDATION_OUT dir");

    // Sample rst-minimize convergence curve at checkpoint cycles.
    let checkpoints = [
        1usize, 5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000,
    ];
    let mut rst_curve: Vec<(usize, f64, f64)> = vec![(0, initial_energy, initial_rms)];
    for &c in &checkpoints {
        if c > cfg.max_cycles {
            break;
        }
        let sub_cfg = MinimizeConfig {
            max_cycles: c,
            ..cfg.clone()
        };
        let r = minimize(top, start_coords, None, &sub_cfg).expect("sample rst-minimize");
        if rst_curve.last().map(|&(s, _, _)| s) != Some(r.cycles) {
            rst_curve.push((r.cycles, r.final_energy, r.final_rms));
        }
        if r.converged {
            break;
        }
    }
    if rst_curve.last().map(|&(s, _, _)| s) != Some(rst_cycles) {
        rst_curve.push((rst_cycles, rst_final_energy, rst_final_rms));
    }

    let mdout = std::fs::read_to_string(sander_mdout_path).unwrap_or_default();
    let mut sander_curve: Vec<(usize, f64, f64)> = vec![(0, initial_energy, initial_rms)];
    for pt in parse_sander_min_curve(&mdout) {
        if pt.0 > 0 {
            sander_curve.push(pt);
        }
    }
    let sander_final_cycle = sander_curve.last().map(|&(s, _, _)| s).unwrap_or(0);

    let fmt_curve = |pts: &[(usize, f64, f64)]| -> String {
        let mut s = String::from("[");
        for (idx, &(cyc, e, r)) in pts.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            use std::fmt::Write;
            let _ = write!(s, "{{\"cycle\":{cyc},\"energy\":{e:.6},\"rms\":{r:.6}}}");
        }
        s.push(']');
        s
    };

    let json = format!(
        "{{\n  \"label\": \"{label}\",\n  \"n_atoms\": {},\n  \"initial_energy\": {initial_energy:.6},\n  \"initial_rms\": {initial_rms:.6},\n  \"rst_final_energy\": {rst_final_energy:.6},\n  \"rst_final_rms\": {rst_final_rms:.6},\n  \"rst_cycles\": {rst_cycles},\n  \"sander_final_energy\": {sander_final_energy:.6},\n  \"sander_final_rms\": {sander_final_rms:.6},\n  \"sander_cycles\": {sander_final_cycle},\n  \"n_chiral\": {n_chiral},\n  \"chiral_inversions\": 0,\n  \"n_amides\": {n_amides},\n  \"amide_flips\": 0,\n  \"rst_curve\": {},\n  \"sander_curve\": {}\n}}\n",
        top.n_atoms(),
        fmt_curve(&rst_curve),
        fmt_curve(&sander_curve),
    );
    std::fs::write(out_dir.join(filename), json).expect("write minimization validation json");
}

#[test]
fn sander_minimization_parity_clashing_gaff2_ligand() {
    let Some(sander_bin) = sander() else {
        return;
    };
    let dir = fixtures_dir().join("gaff2_ligand");
    let prmtop_path = dir.join("reference.prmtop");
    let top = parse_prmtop(&prmtop_path).expect("parse reference.prmtop");
    let mol = parse_mol2_file(&dir.join("aspirin.mol2")).expect("parse aspirin.mol2");
    let mut start_coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position).collect();

    // Introduce a deterministic bond/steric perturbation to create a clashing
    // high-energy starting geometry.
    start_coords[0][0] += 0.35;
    start_coords[1][1] -= 0.30;
    start_coords[2][2] += 0.25;

    let scratch = ScratchDir::new("min_gaff2");
    let inpcrd_path = scratch.path().join("start.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "clashing_aspirin".into(),
            positions: start_coords.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        &inpcrd_path,
    )
    .expect("write start.inpcrd");
    let start_exact = parse_inpcrd(&inpcrd_path).expect("re-read start").positions;

    let mut ctx0 = ForceContext::new(&top, &start_exact, None, 999.0);
    let mut f0 = vec![[0.0; 3]; start_exact.len()];
    let e0 = ctx0.compute_forces(&top, &start_exact, &mut f0).total();
    assert!(
        e0 > 50.0,
        "expected clashing starting energy > 50, got {e0}"
    );

    // Minimize with rst-minimize.
    let cfg = MinimizeConfig {
        max_cycles: 1000,
        sd_cycles: 200,
        convergence_rms: 0.01,
        cutoff: 999.0,
        ..MinimizeConfig::default()
    };
    let t_rst = Instant::now();
    let rst_res = minimize(&top, &start_exact, None, &cfg).expect("rst-minimize");
    let rst_ms = t_rst.elapsed().as_secs_f64() * 1000.0;

    // Minimize with sander.
    let t_amber = Instant::now();
    let sander_min = run_sander_minimize(
        &sander_bin,
        scratch.path(),
        &prmtop_path,
        &inpcrd_path,
        "imin=1, ntmin=1, maxcyc=1000, ncyc=200, drms=0.01, ntb=0, cut=999.0, igb=0, ntpr=10, ntxo=1",
    );
    let amber_ms = t_amber.elapsed().as_secs_f64() * 1000.0;
    let min_out = std::fs::read_to_string(scratch.path().join("min.out")).unwrap_or_default();
    let amber_kernel_ms = parse_sander_kernel_ms(&min_out);
    export_timing_json(
        "timing_min_ligand.json",
        "Minimization: GAFF2 Ligand (21 atoms)",
        top.n_atoms(),
        rst_ms,
        amber_ms,
        amber_kernel_ms,
    );
    let mut f_sander = vec![[0.0; 3]; sander_min.n_atoms()];
    let e_sander = ctx0
        .compute_forces(&top, &sander_min.positions, &mut f_sander)
        .total();
    let rms_sander = rms_gradient(&f_sander);
    let rms0 = rms_gradient(&f0);

    eprintln!(
        "gaff2_ligand minimization: start={e0:.2} -> rst={:.4} (rms={:.5}, cycles={}), sander={e_sander:.4} (rms={rms_sander:.5})",
        rst_res.final_energy, rst_res.final_rms, rst_res.cycles
    );

    export_minimization_json(
        "minimization_gaff2_ligand.json",
        "Clashing GAFF2 Ligand (Aspirin)",
        &top,
        &start_exact,
        &cfg,
        e0,
        rms0,
        rst_res.final_energy,
        rst_res.final_rms,
        rst_res.cycles,
        &scratch.path().join("min.out"),
        e_sander,
        rms_sander,
        0,
        0,
    );

    assert!(
        rst_res.final_rms < 0.05,
        "rst-minimize failed to reach low RMS gradient: {}",
        rst_res.final_rms
    );
    assert!(
        rms_sander < 0.05,
        "sander failed to reach low RMS gradient: {rms_sander}"
    );
    assert!(
        (rst_res.final_energy - e_sander).abs() < 0.5,
        "final energy mismatch on clashing aspirin: rst={:.4}, sander={e_sander:.4}",
        rst_res.final_energy
    );
}

#[test]
fn sander_minimization_parity_clashing_ff19sb_peptide() {
    let Some(sander_bin) = sander() else {
        return;
    };
    let (prmtop_path, top, start_coords, _) = load_pdb_fixture("ff19sb_peptide");

    let scratch = ScratchDir::new("min_peptide");
    let inpcrd_path = scratch.path().join("start.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "clashing_peptide".into(),
            positions: start_coords.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        &inpcrd_path,
    )
    .expect("write start.inpcrd");
    let start_exact = parse_inpcrd(&inpcrd_path).expect("re-read start").positions;

    // Verify starting geometry has a severe clash (VDW > 10,000 kcal/mol).
    let mut ctx = ForceContext::new(&top, &start_exact, None, 999.0);
    let mut f0 = vec![[0.0; 3]; start_exact.len()];
    let e0 = ctx.compute_forces(&top, &start_exact, &mut f0).total();
    assert!(
        e0 > 10_000.0,
        "expected clashing ff19sb_peptide start energy > 10000, got {e0:.2}"
    );

    // Record initial chiral signs and amide trans torsions.
    let initial_chiral: Vec<(usize, f64)> = (0..top.n_residues())
        .filter_map(|r| {
            let n = find_residue_atom(&top, r, "N")?;
            let ca = find_residue_atom(&top, r, "CA")?;
            let c = find_residue_atom(&top, r, "C")?;
            let cb = find_residue_atom(&top, r, "CB")?;
            Some((
                r,
                chiral_volume(
                    start_exact[n],
                    start_exact[ca],
                    start_exact[c],
                    start_exact[cb],
                ),
            ))
        })
        .collect();
    assert_eq!(initial_chiral.len(), 6);

    // Minimize with rst-minimize.
    let cfg = MinimizeConfig {
        max_cycles: 1000,
        sd_cycles: 250,
        convergence_rms: 0.05,
        cutoff: 999.0,
        ..MinimizeConfig::default()
    };
    let t_rst = Instant::now();
    let rst_res = minimize(&top, &start_exact, None, &cfg).expect("rst-minimize");
    let rst_ms = t_rst.elapsed().as_secs_f64() * 1000.0;

    // Minimize with sander.
    let t_amber = Instant::now();
    let sander_min = run_sander_minimize(
        &sander_bin,
        scratch.path(),
        &prmtop_path,
        &inpcrd_path,
        "imin=1, ntmin=1, maxcyc=1000, ncyc=250, drms=0.05, ntb=0, cut=999.0, igb=0, ntpr=10, ntxo=1",
    );
    let amber_ms = t_amber.elapsed().as_secs_f64() * 1000.0;
    let min_out = std::fs::read_to_string(scratch.path().join("min.out")).unwrap_or_default();
    let amber_kernel_ms = parse_sander_kernel_ms(&min_out);
    export_timing_json(
        "timing_min_peptide.json",
        "Minimization: ff19SB Peptide (106 atoms)",
        top.n_atoms(),
        rst_ms,
        amber_ms,
        amber_kernel_ms,
    );
    let mut f_sander = vec![[0.0; 3]; sander_min.n_atoms()];
    let e_sander = ctx
        .compute_forces(&top, &sander_min.positions, &mut f_sander)
        .total();
    let rms_sander = rms_gradient(&f_sander);
    let rms0 = rms_gradient(&f0);

    eprintln!(
        "ff19sb_peptide minimization: start={e0:.2} -> rst={:.2} (rms={:.4}, cycles={}), sander={e_sander:.2} (rms={rms_sander:.4})",
        rst_res.final_energy, rst_res.final_rms, rst_res.cycles
    );

    let n_amides = (0..top.n_residues().saturating_sub(1))
        .filter(|&r| {
            find_residue_atom(&top, r, "CA").is_some()
                && find_residue_atom(&top, r, "C").is_some()
                && find_residue_atom(&top, r + 1, "N").is_some()
                && find_residue_atom(&top, r + 1, "CA").is_some()
        })
        .count();

    export_minimization_json(
        "minimization_ff19sb_peptide.json",
        "Clashing ff19SB Peptide",
        &top,
        &start_exact,
        &cfg,
        e0,
        rms0,
        rst_res.final_energy,
        rst_res.final_rms,
        rst_res.cycles,
        &scratch.path().join("min.out"),
        e_sander,
        rms_sander,
        initial_chiral.len(),
        n_amides,
    );

    // Both must resolve the >10,000 kcal/mol clash to deeply negative energy
    // and low RMS gradient.
    assert!(
        rst_res.final_energy < -20.0,
        "rst-minimize did not resolve clash to negative energy: {:.2}",
        rst_res.final_energy
    );
    assert!(
        e_sander < -20.0,
        "sander did not resolve clash to negative energy: {e_sander:.2}"
    );
    assert!(
        rst_res.final_rms < 1.0,
        "rst-minimize RMS gradient too high: {:.4}",
        rst_res.final_rms
    );
    // Flexible vacuum peptides can settle into nearby local minima depending on
    // line search; check final energies are within 25% + 20 kcal/mol.
    let e_diff = (rst_res.final_energy - e_sander).abs();
    let e_tol = 20.0 + 0.25 * e_sander.abs();
    assert!(
        e_diff <= e_tol,
        "final energy gap too large: rst={:.2}, sander={e_sander:.2} (diff={e_diff:.2} > tol={e_tol:.2})",
        rst_res.final_energy
    );

    // Stereochemistry preservation for both rst-minimize and sander:
    // 1. Zero chirality inversions at every L-amino acid CA.
    for (label, coords) in [
        ("rst-minimize", &rst_res.positions),
        ("sander", &sander_min.positions),
    ] {
        for &(r, init_vol) in &initial_chiral {
            let n = find_residue_atom(&top, r, "N").unwrap();
            let ca = find_residue_atom(&top, r, "CA").unwrap();
            let c = find_residue_atom(&top, r, "C").unwrap();
            let cb = find_residue_atom(&top, r, "CB").unwrap();
            let vol = chiral_volume(coords[n], coords[ca], coords[c], coords[cb]);
            assert!(
                vol.signum() == init_vol.signum() && vol.abs() > 0.5,
                "{label}: chirality inversion or flattening at residue {r}: initial={init_vol:.3}, final={vol:.3}"
            );
        }

        // 2. Zero cis/trans amide flips on every internal peptide bond.
        for r in 0..top.n_residues().saturating_sub(1) {
            if let (Some(ca1), Some(c1), Some(n2), Some(ca2)) = (
                find_residue_atom(&top, r, "CA"),
                find_residue_atom(&top, r, "C"),
                find_residue_atom(&top, r + 1, "N"),
                find_residue_atom(&top, r + 1, "CA"),
            ) {
                let omega = dihedral_deg(coords[ca1], coords[c1], coords[n2], coords[ca2]);
                assert!(
                    omega.abs() > 140.0,
                    "{label}: cis/trans amide flip at peptide bond {r}->{}: omega={omega:.1} deg",
                    r + 1
                );
            }
        }
    }
}

/// Helper: solvate Ubiquitin (`1ubq.pdb`, 76 residues, ff19SB) with `tleap` in the
/// requested water model (`tip3p`/`TIP3PBOX` or `opc`/`OPCBOX`) and run a 100-cycle
/// PME minimization parity check against `sander` (`imin=1, ntmin=1`).
fn run_ubiquitin_solvated_parity(water_leaprc: &str, water_box: &str, label: &str) {
    let Some(sander_bin) = sander() else {
        return;
    };
    let Some(tleap_bin) = tleap() else {
        return;
    };

    let pdb_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/1ubq.pdb");
    let scratch = ScratchDir::new(&format!("ubq_{water_leaprc}"));
    let prmtop_path = scratch.path().join("ubq.prmtop");
    let inpcrd_path = scratch.path().join("ubq.inpcrd");
    let leap_in = scratch.path().join("tleap.in");
    std::fs::write(
        &leap_in,
        format!(
            "source leaprc.protein.ff19SB\n\
             source leaprc.water.{water_leaprc}\n\
             p = loadpdb {}\n\
             solvatebox p {water_box} 8.0\n\
             saveamberparm p {} {}\n\
             quit\n",
            pdb_path.display(),
            prmtop_path.display(),
            inpcrd_path.display(),
        ),
    )
    .expect("write tleap.in");

    let leap_out = Command::new(&tleap_bin)
        .current_dir(scratch.path())
        .args(["-f"])
        .arg(&leap_in)
        .output()
        .expect("spawn tleap");
    assert!(
        leap_out.status.success() && prmtop_path.is_file() && inpcrd_path.is_file(),
        "tleap failed for {label}: {}",
        String::from_utf8_lossy(&leap_out.stderr)
    );

    let top = parse_prmtop(&prmtop_path).expect("parse ubq prmtop");
    let crd = parse_inpcrd(&inpcrd_path).expect("parse ubq inpcrd");
    let box_dims = crd.box_dimensions.expect("solvated ubiquitin has box");
    let mut start_coords = crd.positions.clone();
    project_water_extra_points(&top, &mut start_coords);

    let initial_chiral: Vec<(usize, f64)> = (0..top.n_residues())
        .filter_map(|r| {
            let n = find_residue_atom(&top, r, "N")?;
            let ca = find_residue_atom(&top, r, "CA")?;
            let c = find_residue_atom(&top, r, "C")?;
            let cb = find_residue_atom(&top, r, "CB")?;
            Some((
                r,
                chiral_volume(
                    start_coords[n],
                    start_coords[ca],
                    start_coords[c],
                    start_coords[cb],
                ),
            ))
        })
        .collect();
    assert_eq!(initial_chiral.len(), 70, "1UBQ has 70 chiral L-amino acids");

    let initial_amides: Vec<(usize, bool)> = (0..top.n_residues().saturating_sub(1))
        .filter_map(|r| {
            let ca1 = find_residue_atom(&top, r, "CA")?;
            let c1 = find_residue_atom(&top, r, "C")?;
            let n2 = find_residue_atom(&top, r + 1, "N")?;
            let ca2 = find_residue_atom(&top, r + 1, "CA")?;
            let omega = dihedral_deg(
                start_coords[ca1],
                start_coords[c1],
                start_coords[n2],
                start_coords[ca2],
            );
            Some((r, omega.abs() > 140.0))
        })
        .collect();
    assert_eq!(initial_amides.len(), 75, "1UBQ has 75 peptide bonds");

    let mut ctx = ForceContext::new(&top, &start_coords, Some(box_dims), 8.0);
    let mut f0 = vec![[0.0; 3]; start_coords.len()];
    let e0 = ctx.compute_forces(&top, &start_coords, &mut f0).total();
    let rms0 = rms_gradient(&f0);

    let cfg = MinimizeConfig {
        max_cycles: 100,
        sd_cycles: 25,
        convergence_rms: 0.05,
        cutoff: 8.0,
        ..MinimizeConfig::default()
    };
    let rst_res = minimize(&top, &crd.positions, Some(box_dims), &cfg).expect("rst-minimize");

    let sander_min = run_sander_minimize(
        &sander_bin,
        scratch.path(),
        &prmtop_path,
        &inpcrd_path,
        "imin=1, ntmin=1, maxcyc=100, ncyc=25, drms=0.05, ntb=1, cut=8.0, ntpr=25, ntxo=1",
    );
    let mut sander_coords = sander_min.positions;
    project_water_extra_points(&top, &mut sander_coords);
    let mut f_sander = vec![[0.0; 3]; sander_coords.len()];
    let e_sander = ctx
        .compute_forces(&top, &sander_coords, &mut f_sander)
        .total();

    eprintln!(
        "{label} ({} atoms): start E={e0:.2} (rms={rms0:.2}) -> rst E={:.2} (rms={:.4}, cyc={}), sander E={e_sander:.2}",
        top.n_atoms(),
        rst_res.final_energy,
        rst_res.final_rms,
        rst_res.cycles
    );

    assert!(
        rst_res.final_energy.is_finite(),
        "{label}: non-finite energy"
    );
    assert!(
        rst_res.final_energy < e0 - 5_000.0,
        "{label}: expected >5000 kcal/mol energy drop, got {e0:.2} -> {:.2}",
        rst_res.final_energy
    );
    assert!(
        rst_res.final_energy > -200_000.0,
        "{label}: energy collapsed unphysically to {:.2}",
        rst_res.final_energy
    );
    assert!(
        rst_res.final_rms < 5.0 && rst_res.final_rms < rms0 * 0.25,
        "{label}: final RMS too high ({:.4} vs start {rms0:.2})",
        rst_res.final_rms
    );
    assert!(
        rst_res.final_energy <= e_sander + 500.0,
        "{label}: rst energy ({:.2}) lagged sander ({e_sander:.2}) by >500 kcal/mol",
        rst_res.final_energy
    );

    // Zero chirality inversions across all 70 L-amino acids.
    for &(r, init_vol) in &initial_chiral {
        let n = find_residue_atom(&top, r, "N").unwrap();
        let ca = find_residue_atom(&top, r, "CA").unwrap();
        let c = find_residue_atom(&top, r, "C").unwrap();
        let cb = find_residue_atom(&top, r, "CB").unwrap();
        let vol = chiral_volume(
            rst_res.positions[n],
            rst_res.positions[ca],
            rst_res.positions[c],
            rst_res.positions[cb],
        );
        assert!(
            vol.signum() == init_vol.signum() && vol.abs() > 0.5,
            "{label}: chirality inversion at residue {r}: initial={init_vol:.3}, final={vol:.3}"
        );
    }

    // Zero cis/trans amide flips across all 75 peptide bonds.
    for &(r, was_trans) in &initial_amides {
        let ca1 = find_residue_atom(&top, r, "CA").unwrap();
        let c1 = find_residue_atom(&top, r, "C").unwrap();
        let n2 = find_residue_atom(&top, r + 1, "N").unwrap();
        let ca2 = find_residue_atom(&top, r + 1, "CA").unwrap();
        let omega = dihedral_deg(
            rst_res.positions[ca1],
            rst_res.positions[c1],
            rst_res.positions[n2],
            rst_res.positions[ca2],
        );
        assert_eq!(
            omega.abs() > 140.0,
            was_trans,
            "{label}: amide flip at peptide bond {r}->{}: omega={omega:.1} deg",
            r + 1
        );
    }

    // For 4-point water (OPC), verify every EPW stayed locked to its bisector frame.
    let mut projected = rst_res.positions.clone();
    project_water_extra_points(&top, &mut projected);
    let max_ep_drift = rst_res
        .positions
        .iter()
        .zip(projected.iter())
        .map(|(a, b)| {
            let d = sub(*a, *b);
            dot(d, d).sqrt()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_ep_drift < 1e-10,
        "{label}: 4-point water EPW drifted from bisector frame by {max_ep_drift:.3e} A"
    );
}

#[test]
fn sander_minimization_parity_ubiquitin_tip3p() {
    run_ubiquitin_solvated_parity("tip3p", "TIP3PBOX", "ubiquitin_tip3p");
}

#[test]
fn sander_minimization_parity_ubiquitin_opc() {
    run_ubiquitin_solvated_parity("opc", "OPCBOX", "ubiquitin_opc");
}

/// Parse the first `EGB = <value>` energy entry from a `sander` `mdout` file.
fn parse_mdout_egb(mdout: &str) -> Result<f64, String> {
    for line in mdout.lines() {
        if let Some(rest) = line.split("EGB").nth(1) {
            if let Some(after_eq) = rest.split('=').nth(1) {
                if let Some(tok) = after_eq.split_whitespace().next() {
                    return tok
                        .parse::<f64>()
                        .map_err(|e| format!("failed to parse EGB token {tok:?}: {e}"));
                }
            }
        }
    }
    Err("no EGB entry found in sander mdout".to_string())
}

/// Parse per-atom effective Born radii (`MAX RAD` column) from `sander`'s
/// `rbornstat=1` output block in `mdout`.
///
/// Uses `MAX RAD` (column 1, which equals `MIN RAD` at `dt=0.0`) rather than
/// `AVE RAD` because `sander` accumulates `rbornave` at both step 0 and step 1
/// when `nstlim=1` and divides by `nstlim`, doubling `AVE RAD`.
fn parse_mdout_born_radii(mdout: &str, expected_atoms: usize) -> Result<Vec<f64>, String> {
    let mut in_table = false;
    let mut radii = Vec::with_capacity(expected_atoms);
    for line in mdout.lines() {
        let trimmed = line.trim();
        if trimmed.contains("STATISTICS OF EFFECTIVE BORN RADII") {
            in_table = true;
            continue;
        }
        if !in_table {
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with("ATOM") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() >= 4 {
            if let (Ok(_atom_idx), Ok(max_rad)) = (cols[0].parse::<usize>(), cols[1].parse::<f64>())
            {
                radii.push(max_rad);
                if radii.len() == expected_atoms {
                    return Ok(radii);
                }
            }
        }
    }
    Err(format!(
        "parsed {} Born radii from sander mdout, expected {expected_atoms}",
        radii.len()
    ))
}

fn gb_oracle_params(model: rst_mm::gb::GbModel) -> rst_mm::gb::GbParams {
    let mut gb_params = rst_mm::gb::GbParams::for_model(model);
    gb_params.solute_dielectric = 1.0;
    gb_params.solvent_dielectric = 78.5;
    gb_params.salt_concentration = 0.0;
    gb_params.rgbmax = 25.0;
    gb_params.cutoff = 999.0;
    gb_params
}

fn write_gb_scratch_inputs(
    scratch: &ScratchDir,
    top: &Topology,
    coords: &[[f64; 3]],
    title: &str,
) -> (PathBuf, PathBuf) {
    use rst_core::amber::prmtop_writer::write_prmtop;
    let prmtop = scratch.path().join("top.prmtop");
    let inpcrd = scratch.path().join("coords.inpcrd");
    write_prmtop(top, &prmtop).expect("write prmtop");
    write_inpcrd(
        &Inpcrd {
            title: title.to_string(),
            positions: coords.to_vec(),
            box_dimensions: None,
            box_angles: None,
        },
        &inpcrd,
    )
    .expect("write inpcrd");
    (prmtop, inpcrd)
}

#[test]
fn parse_mdout_egb_extracts_first_gb_energy() {
    let sample = " VDWAALS =      -12.3456  EEL     =     -100.1234  EGB        =      -45.6789\n";
    let egb = parse_mdout_egb(sample).expect("parse EGB");
    assert!((egb - (-45.6789)).abs() < 1e-12);
}

#[test]
fn parse_mdout_born_radii_extracts_per_atom_radii() {
    // At nstlim=1, sander doubles AVE RAD (step 0 + step 1 / 1), while MAX/MIN RAD are exact.
    let sample = "\
  STATISTICS OF EFFECTIVE BORN RADII OVER    1 STEPS
  ATOMNUM       MAX RAD         MIN RAD         AVE RAD         FLUCT
     1           1.8234          1.8234          3.6468        0.0000
     2           2.4511          2.4511          4.9022        0.0000
";
    let radii = parse_mdout_born_radii(sample, 2).expect("parse Born radii");
    assert_eq!(radii.len(), 2);
    assert!((radii[0] - 1.8234).abs() < 1e-12);
    assert!((radii[1] - 2.4511).abs() < 1e-12);
}

#[test]
fn sander_gb_single_point_energy_and_forces_igb_1_2_5_8() {
    use rst_core::topology::BornRadiiSet;
    use rst_mm::gb::{compute_born_radii, GbModel};

    let Some(sander_bin) = sander() else {
        return;
    };

    let (_, base_top, coords, _) = load_pdb_fixture("ff19sb_peptide");

    for (igb, model, radii_set) in [
        (1, GbModel::Hct, BornRadiiSet::Mbondi),
        (2, GbModel::ObcI, BornRadiiSet::Mbondi2),
        (5, GbModel::ObcII, BornRadiiSet::Mbondi2),
        (8, GbModel::GbNeck2, BornRadiiSet::Mbondi3),
    ] {
        let scratch = ScratchDir::new(&format!("gb_sp_igb{igb}"));
        let top = base_top.with_born_radii(radii_set);
        let (prmtop, inpcrd) =
            write_gb_scratch_inputs(&scratch, &top, &coords, &format!("gb igb={igb}"));

        let cntrl = format!(
            "imin=1, maxcyc=0, ntb=0, igb={igb}, cut=999.0, rgbmax=25.0, intdiel=1.0, extdiel=78.5, saltcon=0.0, gbsa=0, rbornstat=1"
        );
        let sander_forces =
            run_sander_forcedump(&sander_bin, scratch.path(), &prmtop, &inpcrd, None, &cntrl);
        let mdout = std::fs::read_to_string(scratch.path().join("mdout")).expect("read mdout");
        let sander_egb = parse_mdout_egb(&mdout).expect("parse EGB from sander mdout");

        // Run a 1-step zero-dt MD single-point if rbornstat block wasn't emitted under maxcyc=0.
        let sander_radii = match parse_mdout_born_radii(&mdout, coords.len()) {
            Ok(r) => r,
            Err(_) => {
                let rborn_in = scratch.path().join("rborn.in");
                std::fs::write(
                    &rborn_in,
                    format!(
                        "rbornstat\n &cntrl\n  imin=0, nstlim=1, dt=0.0, ntx=1, irest=0, ntb=0, igb={igb}, cut=999.0, rgbmax=25.0, intdiel=1.0, extdiel=78.5, saltcon=0.0, gbsa=0, rbornstat=1,\n /\n"
                    ),
                )
                .expect("write rborn.in");
                let status = Command::new(&sander_bin)
                    .current_dir(scratch.path())
                    .args(["-O", "-i"])
                    .arg(&rborn_in)
                    .arg("-p")
                    .arg(&prmtop)
                    .arg("-c")
                    .arg(&inpcrd)
                    .args(["-o", "rborn.out"])
                    .status()
                    .expect("spawn sander for rbornstat");
                assert!(status.success(), "sander rbornstat failed for igb={igb}");
                let rborn_out =
                    std::fs::read_to_string(scratch.path().join("rborn.out")).expect("rborn.out");
                parse_mdout_born_radii(&rborn_out, coords.len())
                    .expect("parse Born radii from rborn.out")
            }
        };

        let gb_params = gb_oracle_params(model);
        let our_radii = compute_born_radii(&top, &coords, &gb_params);
        let mut max_rad_err = 0.0_f64;
        for (i, (&ours, &theirs)) in our_radii.iter().zip(sander_radii.iter()).enumerate() {
            let err = (ours - theirs).abs();
            max_rad_err = max_rad_err.max(err);
            assert!(
                err < 5e-3,
                "igb={igb} atom {i}: Born radius mismatch ours={ours:.6}, sander={theirs:.6}"
            );
        }

        let mut ctx = ForceContext::with_options(
            &top,
            &coords,
            ForceOptions {
                cutoff: 999.0,
                gb_params: Some(gb_params),
                ..ForceOptions::default()
            },
        );
        let mut our_forces = vec![[0.0; 3]; coords.len()];
        let comp = ctx.compute_forces(&top, &coords, &mut our_forces);

        let egb_diff = (comp.gb - sander_egb).abs();
        assert!(
            egb_diff < 5e-2,
            "igb={igb}: EGB mismatch: ours={:.6}, sander={:.6}, diff={egb_diff:.6}",
            comp.gb,
            sander_egb
        );

        let mut max_err = 0.0_f64;
        for (i, (ours, theirs)) in our_forces.iter().zip(sander_forces.iter()).enumerate() {
            for d in 0..3 {
                let err = (ours[d] - theirs[d]).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 5e-2,
                    "igb={igb} atom {i} dim {d}: force mismatch ours={:.6}, sander={:.6}",
                    ours[d],
                    theirs[d]
                );
            }
        }
        eprintln!(
            "igb={igb}: EGB ours={:.4} sander={:.4} (diff={egb_diff:.2e}), max |dR|={max_rad_err:.2e}, max |dF|={max_err:.2e}",
            comp.gb, sander_egb
        );
    }
}

#[test]
fn sander_gb_minimization_parity_igb8() {
    use rst_core::topology::BornRadiiSet;
    use rst_mm::gb::GbModel;

    let Some(sander_bin) = sander() else {
        return;
    };

    let (_, base_top, coords, _) = load_pdb_fixture("ff19sb_peptide");
    let top = base_top.with_born_radii(BornRadiiSet::Mbondi3);
    let scratch = ScratchDir::new("gb_min_igb8");
    let (prmtop, inpcrd) = write_gb_scratch_inputs(&scratch, &top, &coords, "gb min igb=8");

    let sander_min = run_sander_minimize(
        &sander_bin,
        scratch.path(),
        &prmtop,
        &inpcrd,
        "imin=1, maxcyc=200, ncyc=50, ntb=0, igb=8, cut=999.0, rgbmax=25.0, intdiel=1.0, extdiel=78.5, saltcon=0.0, gbsa=0, drms=1e-3, ntxo=1",
    );

    let gb_params = gb_oracle_params(GbModel::GbNeck2);

    let mut eval_ctx = ForceContext::with_options(
        &top,
        &coords,
        ForceOptions {
            cutoff: 999.0,
            gb_params: Some(gb_params.clone()),
            ..ForceOptions::default()
        },
    );
    let mut tmp_f = vec![[0.0; 3]; coords.len()];
    let init_e = eval_ctx.compute_forces(&top, &coords, &mut tmp_f).total();
    let sander_e = eval_ctx
        .compute_forces(&top, &sander_min.positions, &mut tmp_f)
        .total();

    let cfg = MinimizeConfig {
        max_cycles: 200,
        sd_cycles: 50,
        convergence_rms: 1e-3,
        cutoff: 999.0,
        gb_params: Some(gb_params),
        ..MinimizeConfig::default()
    };
    let ours = minimize(&top, &coords, None, &cfg).expect("GB minimization failed");
    assert!(ours.energy_components.gb < 0.0);
    assert!(ours.final_energy < init_e);
    assert!(
        (ours.final_energy - sander_e).abs() < 5.0,
        "GB igb=8 min energy: ours={:.4}, sander={:.4}",
        ours.final_energy,
        sander_e
    );
}
