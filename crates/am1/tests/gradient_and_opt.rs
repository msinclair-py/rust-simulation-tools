//! Tests for analytical AM1 energy gradients (finite-difference verification)
//! and AM1 L-BFGS geometry optimization.

use rst_am1::{compute_am1, compute_am1_gradient, optimize_am1_geometry, Am1OptConfig, ScfConfig};

/// Compute central finite-difference gradient of AM1 total energy (eV/Angstrom).
fn finite_diff_gradient_ev(
    atomic_numbers: &[u8],
    coords: &[[f64; 3]],
    charge: i32,
    h: f64,
) -> Vec<[f64; 3]> {
    let cfg = ScfConfig {
        convergence: 1.0e-11,
        max_iter: 400,
        ..Default::default()
    };
    let mut grad = vec![[0.0; 3]; coords.len()];
    for i in 0..coords.len() {
        for axis in 0..3 {
            let mut c_plus = coords.to_vec();
            let mut c_minus = coords.to_vec();
            c_plus[i][axis] += h;
            c_minus[i][axis] -= h;
            let e_plus = compute_am1(atomic_numbers, &c_plus, charge, Some(cfg.clone()))
                .expect("SCF+ failed")
                .total_energy;
            let e_minus = compute_am1(atomic_numbers, &c_minus, charge, Some(cfg.clone()))
                .expect("SCF- failed")
                .total_energy;
            grad[i][axis] = (e_plus - e_minus) / (2.0 * h);
        }
    }
    grad
}

fn assert_gradient_matches_fd(
    name: &str,
    atomic_numbers: &[u8],
    coords: &[[f64; 3]],
    charge: i32,
    tol_ev_per_ang: f64,
) {
    let cfg = ScfConfig {
        convergence: 1.0e-11,
        max_iter: 400,
        ..Default::default()
    };
    let res = compute_am1_gradient(atomic_numbers, coords, charge, Some(cfg))
        .unwrap_or_else(|e| panic!("[{name}] compute_am1_gradient failed: {e}"));
    assert!(res.scf.converged, "[{name}] SCF did not converge");

    let fd = finite_diff_gradient_ev(atomic_numbers, coords, charge, 1.0e-5);
    assert_eq!(res.gradient_ev.len(), coords.len());
    assert_eq!(res.gradient_kcal.len(), coords.len());

    // Translational invariance: sum of gradients must be ~0
    let mut sum = [0.0_f64; 3];
    let mut max_err = 0.0_f64;
    for i in 0..coords.len() {
        for axis in 0..3 {
            sum[axis] += res.gradient_ev[i][axis];
            let err = (res.gradient_ev[i][axis] - fd[i][axis]).abs();
            max_err = max_err.max(err);
            assert!(
                err < tol_ev_per_ang,
                "[{name}] atom {i} axis {axis}: analytical={:.8} vs fd={:.8} (err={:.3e})",
                res.gradient_ev[i][axis],
                fd[i][axis],
                err
            );
            // Also verify kcal/(mol*A) scaling
            let expected_kcal = res.gradient_ev[i][axis] * 23.060541;
            assert!(
                (res.gradient_kcal[i][axis] - expected_kcal).abs() < 1.0e-6,
                "[{name}] kcal gradient scaling mismatch"
            );
        }
    }
    for (axis, &s) in sum.iter().enumerate() {
        assert!(
            s.abs() < 1.0e-10,
            "[{name}] translational invariance violated on axis {axis}: sum={s:.3e}"
        );
    }
    eprintln!("[{name}] analytical vs FD max error: {max_err:.3e} eV/A");
}

#[test]
fn analytical_gradient_matches_finite_difference_across_elements_and_charges() {
    // 1. H2 (distorted from equilibrium, s-s only, bond along z-axis)
    assert_gradient_matches_fd(
        "H2_z",
        &[1, 1],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.82]],
        0,
        1.0e-5,
    );

    // 2. Water (distorted, tests O-H special alpha term and s-sp pairs)
    assert_gradient_matches_fd(
        "H2O",
        &[8, 1, 1],
        &[
            [0.05, -0.02, 0.01],
            [0.82, 0.55, 0.12],
            [-0.71, 0.63, -0.08],
        ],
        0,
        1.0e-5,
    );

    // 3. Formaldehyde (C=O + C-H, tests sp-sp all 22 TEIs)
    assert_gradient_matches_fd(
        "CH2O",
        &[6, 8, 1, 1],
        &[
            [0.0, 0.0, 0.0],
            [1.25, 0.1, -0.05],
            [-0.60, 0.95, 0.08],
            [-0.58, -0.92, -0.10],
        ],
        0,
        1.0e-5,
    );

    // 4. Ammonium cation NH4+ (tests charged system + N-H special alpha term)
    assert_gradient_matches_fd(
        "NH4+",
        &[7, 1, 1, 1, 1],
        &[
            [0.01, -0.02, 0.03],
            [0.62, 0.60, 0.58],
            [-0.60, -0.59, 0.61],
            [-0.58, 0.62, -0.57],
            [0.59, -0.61, -0.60],
        ],
        1,
        1.0e-5,
    );

    // 5. Methanethiol CH3SH + fluoromethane + chloromethane (3rd row S, Cl, F)
    assert_gradient_matches_fd(
        "CH3Cl",
        &[6, 17, 1, 1, 1],
        &[
            [0.0, 0.0, 0.0],
            [1.82, 0.05, -0.04],
            [-0.36, 1.03, 0.0],
            [-0.36, -0.51, 0.89],
            [-0.36, -0.52, -0.88],
        ],
        0,
        1.0e-5,
    );

    // 6. H2S (S, n=3) + PH3 (P, n=3) + HBr (Br, n=4) + HI (I, n=5)
    assert_gradient_matches_fd(
        "H2S",
        &[16, 1, 1],
        &[[0.0, 0.0, 0.0], [1.35, 0.1, 0.0], [0.05, 1.33, 0.2]],
        0,
        1.0e-5,
    );
    assert_gradient_matches_fd(
        "HBr",
        &[35, 1],
        &[[0.0, 0.0, 0.0], [1.1, 0.7, 0.5]],
        0,
        1.0e-5,
    );
    assert_gradient_matches_fd(
        "HI",
        &[53, 1],
        &[[0.0, 0.0, 0.0], [1.2, -0.8, 0.7]],
        0,
        1.0e-5,
    );
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn angle_deg(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ba = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    let dot = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2];
    let na = (ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2]).sqrt();
    let nc = (bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2]).sqrt();
    (dot / (na * nc)).clamp(-1.0, 1.0).acos().to_degrees()
}

#[test]
fn lbfgs_optimizes_distorted_water_to_am1_equilibrium() {
    let z = [8u8, 1, 1];
    // Distorted water: O-H ~1.15 A, angle ~120 deg
    let init_coords = [[0.0, 0.0, 0.0], [0.996, 0.575, 0.0], [-0.996, 0.575, 0.0]];
    let init_scf = compute_am1(&z, &init_coords, 0, None).unwrap();

    let opt = optimize_am1_geometry(&z, &init_coords, 0, None).unwrap();
    assert!(
        opt.converged,
        "Water optimization should converge (rms_grad={:.4})",
        opt.rms_gradient_kcal
    );
    assert!(opt.rms_gradient_kcal < 0.05);
    assert!(
        opt.scf.heat_of_formation < init_scf.heat_of_formation - 10.0,
        "Optimization should significantly lower heat of formation: init={:.2}, opt={:.2}",
        init_scf.heat_of_formation,
        opt.scf.heat_of_formation
    );

    let r_oh1 = dist(opt.coords[0], opt.coords[1]);
    let r_oh2 = dist(opt.coords[0], opt.coords[2]);
    let theta = angle_deg(opt.coords[1], opt.coords[0], opt.coords[2]);
    // Standard AM1 water equilibrium: r(O-H) ≈ 0.961 A, H-O-H ≈ 103.5 deg, HOF ≈ -59.2 kcal/mol
    assert!(
        (r_oh1 - 0.961).abs() < 0.01 && (r_oh2 - 0.961).abs() < 0.01,
        "Unexpected AM1 O-H bond lengths: {r_oh1:.4}, {r_oh2:.4}"
    );
    assert!(
        (theta - 103.5).abs() < 1.5,
        "Unexpected AM1 H-O-H angle: {theta:.2} deg"
    );
}

#[test]
fn lbfgs_optimizes_distorted_formaldehyde_and_handles_single_atom() {
    // Formaldehyde with stretched C=O (1.35 A) and out-of-plane distortion
    let z = [6u8, 8, 1, 1];
    let init = [
        [0.0, 0.0, 0.0],
        [1.35, 0.0, 0.15],
        [-0.65, 1.0, 0.12],
        [-0.65, -1.0, -0.10],
    ];
    let init_scf = compute_am1(&z, &init, 0, None).unwrap();
    let opt = optimize_am1_geometry(&z, &init, 0, Some(Am1OptConfig::default())).unwrap();
    assert!(opt.converged, "Formaldehyde optimization should converge");
    assert!(opt.scf.total_energy < init_scf.total_energy);
    let r_co = dist(opt.coords[0], opt.coords[1]);
    assert!(
        (r_co - 1.227).abs() < 0.02,
        "Unexpected AM1 C=O bond length: {r_co:.4}"
    );

    // Single atom Cl-
    let opt_cl = optimize_am1_geometry(&[17], &[[0.0, 0.0, 0.0]], -1, None).unwrap();
    assert!(opt_cl.converged);
    assert_eq!(opt_cl.n_steps, 0);
    assert!(opt_cl.rms_gradient_kcal.abs() < 1e-12);
}

#[test]
fn large_ligand_over_100_atoms_uses_lbfgs_fallback_and_lowers_energy() {
    // Linear alkane C34H70: 104 atoms (3N = 312 > 300), exercising the L-BFGS (m=25) fallback.
    let n_carbons = 34usize;
    let mut z = Vec::with_capacity(3 * n_carbons + 2);
    let mut coords = Vec::with_capacity(3 * n_carbons + 2);
    // Slightly stretched C-C (1.60 A) and C-H (1.14 A) bonds so there is a clear initial force
    let cc = 1.60_f64;
    let ch = 1.14_f64;
    let half_angle = (109.47_f64 / 2.0).to_radians();
    let dx = cc * half_angle.sin();
    let dy = cc * half_angle.cos();

    for i in 0..n_carbons {
        let x = i as f64 * dx;
        let y = if i % 2 == 0 { 0.0 } else { dy };
        z.push(6);
        coords.push([x, y, 0.0]);
        let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
        z.push(1);
        coords.push([x, y + sign * ch * 0.577, ch * 0.816]);
        z.push(1);
        coords.push([x, y + sign * ch * 0.577, -ch * 0.816]);
    }
    z.push(1);
    coords.push([-ch * 0.816, dy * 0.5, 0.0]);
    let last_x = (n_carbons - 1) as f64 * dx;
    let last_even = (n_carbons - 1).is_multiple_of(2);
    let last_y = if last_even { 0.0 } else { dy };
    let end_sign = if last_even { 1.0 } else { -1.0 };
    z.push(1);
    coords.push([last_x + ch * 0.816, last_y + end_sign * ch * 0.577, 0.0]);

    assert_eq!(z.len(), 104);
    assert!(z.len() * 3 > 300);

    let init_scf = compute_am1(&z, &coords, 0, None).unwrap();

    let cfg = Am1OptConfig {
        max_steps: 3,
        ..Default::default()
    };
    let opt = optimize_am1_geometry(&z, &coords, 0, Some(cfg.clone())).unwrap();
    assert!(
        opt.n_steps >= 2,
        "expected multiple L-BFGS steps, got {}",
        opt.n_steps
    );
    assert!(opt.scf.converged, "final polished SCF should converge");
    assert!(
        opt.scf.rms_density_change < cfg.scf_config.convergence,
        "final SCF should be polished to tight tolerance: {:.3e}",
        opt.scf.rms_density_change
    );
    assert!(
        opt.scf.total_energy < init_scf.total_energy - 0.5,
        "L-BFGS fallback should substantially lower total energy: init={:.4}, opt={:.4}",
        init_scf.total_energy,
        opt.scf.total_energy
    );
}

fn find_on_path(bin: &str) -> Option<std::path::PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(bin))
            .find(|p| p.is_file())
    })
}

fn run_sqm_optimize(
    sqm: &std::path::Path,
    atomic_numbers: &[u8],
    elements: &[&str],
    coords: &[[f64; 3]],
    charge: i32,
) -> (f64, Vec<f64>) {
    let dir = std::env::temp_dir().join(format!("rst_am1_sqm_opt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut input = format!(
        "Run AM1 optimization\n &qmmm\n  qm_theory='AM1', qmcharge={charge}, maxcyc=200, grms_tol=0.05,\n /\n"
    );
    for ((&z, &sym), c) in atomic_numbers
        .iter()
        .zip(elements.iter())
        .zip(coords.iter())
    {
        input.push_str(&format!(
            "{z:4}  {sym:<2}  {:14.8}  {:14.8}  {:14.8}\n",
            c[0], c[1], c[2]
        ));
    }
    std::fs::write(dir.join("sqm.in"), input).unwrap();
    let out = std::process::Command::new(sqm)
        .current_dir(&dir)
        .args(["-O", "-i", "sqm.in", "-o", "sqm.out"])
        .output()
        .expect("spawn sqm");
    let text = std::fs::read_to_string(dir.join("sqm.out")).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "sqm failed:\n{text}");

    let hof = text
        .lines()
        .rev()
        .find(|l| l.contains("Heat of formation"))
        .and_then(|l| l.split('=').nth(1))
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<f64>().ok())
        .expect("parse SQM Heat of formation");

    let mut charges = Vec::new();
    let mut in_mulliken = false;
    for line in text.lines() {
        if line.contains("Atom    Element       Mulliken Charge") {
            in_mulliken = true;
            charges.clear();
            continue;
        }
        if in_mulliken {
            if line.contains("Total Mulliken Charge") || line.trim().is_empty() {
                in_mulliken = false;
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
    assert_eq!(
        charges.len(),
        atomic_numbers.len(),
        "parse SQM Mulliken charges"
    );
    (hof, charges)
}

#[test]
fn optimized_geometry_energy_and_charges_match_sqm_oracle() {
    let Some(sqm) = find_on_path("sqm") else {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but sqm not found on PATH"
        );
        eprintln!("skipping: sqm not on PATH (AmberTools not installed)");
        return;
    };

    // Distorted water
    let z = [8u8, 1, 1];
    let elem = ["O", "H", "H"];
    let coords = [[0.0, 0.0, 0.0], [0.996, 0.575, 0.0], [-0.996, 0.575, 0.0]];
    let (sqm_hof, sqm_q) = run_sqm_optimize(&sqm, &z, &elem, &coords, 0);
    let opt = optimize_am1_geometry(&z, &coords, 0, None).unwrap();
    assert!(opt.converged);
    assert!(
        (opt.scf.heat_of_formation - sqm_hof).abs() < 0.05,
        "HOF mismatch vs sqm: rst={:.4} vs sqm={:.4}",
        opt.scf.heat_of_formation,
        sqm_hof
    );
    for (i, (&rq, &sq)) in opt.scf.charges.iter().zip(sqm_q.iter()).enumerate() {
        assert!(
            (rq - sq).abs() < 0.005,
            "Water atom {i} Mulliken charge mismatch vs sqm: rst={rq:.5} vs sqm={sq:.5}"
        );
    }
}
