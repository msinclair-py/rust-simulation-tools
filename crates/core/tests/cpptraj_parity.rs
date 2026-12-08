//! Cross-validation of `rst-core` trajectory unwrapping and Kabsch alignment
//! against AmberTools `cpptraj`.
//!
//! Skips when `cpptraj` is not on `PATH`, unless `RST_REQUIRE_AMBERTOOLS` is set
//! (CI sets it so the check can never silently pass).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use rst_core::amber::inpcrd::{parse_inpcrd, write_inpcrd, Inpcrd};
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_core::kabsch::kabsch_align;
use rst_core::topology::{Atom, Bond, BondType, BoxInfo, LjTable, Topology, TopologyBuilder};
use rst_core::trajectory::FrameRange;
use rst_core::wrapping::{unwrap_dcd, unwrap_system};

/// `cpptraj` on `PATH`, or `None` (skip) unless `RST_REQUIRE_AMBERTOOLS` is set.
fn cpptraj() -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("cpptraj"))
            .find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but cpptraj is not on PATH"
        );
        eprintln!("skipping: cpptraj not on PATH (AmberTools not installed)");
    }
    found
}

/// Run `cpptraj` with the given input script inside `dir`, returning stdout.
fn run_cpptraj(cpptraj: &Path, dir: &Path, script: &str) -> String {
    let script_path = dir.join("cpptraj.in");
    std::fs::write(&script_path, script).expect("write cpptraj script");
    let output = Command::new(cpptraj)
        .current_dir(dir)
        .args(["-i", "cpptraj.in"])
        .output()
        .expect("spawn cpptraj");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "cpptraj failed (status={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
}

/// Parse `TIME: Trajectory Process : 0.1234 s ( 45.67%)` from `cpptraj` stdout
/// and convert seconds to milliseconds.
fn parse_cpptraj_trajectory_process_ms(stdout: &str) -> Option<f64> {
    for line in stdout.lines() {
        if let Some(idx) = line.find("Trajectory Process") {
            let after_key = &line[idx + "Trajectory Process".len()..];
            if let Some(colon) = after_key.find(':') {
                let after_colon = &after_key[colon + 1..];
                if let Some(tok) = after_colon.split_whitespace().next() {
                    if let Ok(secs) = tok.parse::<f64>() {
                        return Some(secs * 1000.0);
                    }
                }
            }
        }
    }
    None
}

fn export_timing_json(filename: &str, label: &str, rst_ms: f64, amber_ms: f64) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");

    let json = format!(
        "{{\n  \"label\": {label:?},\n  \"rst_ms\": {rst_ms:.3},\n  \"amber_ms\": {amber_ms:.3}\n}}\n"
    );
    std::fs::write(dir.join(filename), json).expect("write cpptraj timing JSON");
}

/// Build a small multi-molecule topology (branched 6-atom polymer, 3-atom ligand, 1-atom ion).
fn multi_molecule_topology(box_dims: Option<[f64; 3]>) -> Topology {
    let mut b = TopologyBuilder::new("cpptraj_parity_sys");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.1)]));
    let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });

    // Molecule 1: 6-atom branched chain (residue 1: MOL)
    b.add_residue("MOL");
    for i in 0..6 {
        b.add_atom(Atom {
            name: format!("C{}", i + 1),
            amber_type: "CT".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.01,
            radius: 1.7,
            screen: 0.72,
        });
    }
    for (i, j) in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)] {
        b.add_bond(Bond { i, j, ty: bt });
    }

    // Molecule 2: 3-atom ligand (residue 2: LIG)
    b.add_residue("LIG");
    for i in 0..3 {
        b.add_atom(Atom {
            name: format!("L{}", i + 1),
            amber_type: "CT".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.01,
            radius: 1.7,
            screen: 0.72,
        });
    }
    b.add_bond(Bond { i: 6, j: 7, ty: bt });
    b.add_bond(Bond { i: 7, j: 8, ty: bt });

    // Molecule 3: 1-atom ion (residue 3: ION)
    b.add_residue("ION");
    b.add_atom(Atom {
        name: "NA".into(),
        amber_type: "Na+".into(),
        lj_type: 0,
        charge: 0.0,
        atomic_number: 11,
        mass: 22.99,
        radius: 1.5,
        screen: 0.72,
    });

    if let Some(dims) = box_dims {
        b.set_box(Some(BoxInfo {
            beta: 90.0,
            dimensions: dims,
            last_solute_residue: 3,
            atoms_per_molecule: vec![6, 3, 1],
            first_solvent_molecule: 4,
            num_extra_points: 0,
        }));
    }

    b.build().expect("build topology")
}

/// Write a sequence of frames as individual high-precision `rst7` files (`6F12.7`).
fn write_rst7_frames(
    dir: &Path,
    prefix: &str,
    frames: &[Vec<[f64; 3]>],
    boxes: Option<&[[f64; 3]]>,
) -> Vec<String> {
    let mut names = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.iter().enumerate() {
        let name = format!("{prefix}_{idx}.rst7");
        let inpcrd = Inpcrd {
            title: format!("frame {idx}"),
            positions: frame.clone(),
            box_dimensions: boxes.map(|b| b[idx]),
            box_angles: boxes.map(|_| [90.0, 90.0, 90.0]),
        };
        write_inpcrd(&inpcrd, dir.join(&name)).expect("write rst7");
        names.push(name);
    }
    names
}

/// Parse `cpptraj` `out rmsd.dat` (skipping `#` header lines, taking column 2).
fn parse_cpptraj_rmsd(path: &Path) -> Vec<f64> {
    let content = std::fs::read_to_string(path).expect("read rmsd.dat");
    content
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|l| {
            let mut cols = l.split_whitespace();
            let _frame = cols.next().expect("frame col");
            cols.next()
                .expect("rmsd col")
                .parse::<f64>()
                .expect("parse rmsd")
        })
        .collect()
}

/// Compute RMSD between two coordinate sets over `indices`.
fn rmsd_over(a: &[[f64; 3]], b: &[[f64; 3]], indices: &[usize]) -> f64 {
    let sum_sq: f64 = indices
        .iter()
        .map(|&i| {
            let dx = a[i][0] - b[i][0];
            let dy = a[i][1] - b[i][1];
            let dz = a[i][2] - b[i][2];
            dx * dx + dy * dy + dz * dz
        })
        .sum();
    (sum_sq / indices.len() as f64).sqrt()
}

/// Rotate point `p` by Euler angles (rx, ry, rz) in radians and translate by `shift`.
fn rigid_transform(p: [f64; 3], angles: [f64; 3], shift: [f64; 3]) -> [f64; 3] {
    let (sx, cx) = angles[0].sin_cos();
    let (sy, cy) = angles[1].sin_cos();
    let (sz, cz) = angles[2].sin_cos();
    // R = Rz * Ry * Rx
    let r00 = cz * cy;
    let r01 = cz * sy * sx - sz * cx;
    let r02 = cz * sy * cx + sz * sx;
    let r10 = sz * cy;
    let r11 = sz * sy * sx + cz * cx;
    let r12 = sz * sy * cx - cz * sx;
    let r20 = -sy;
    let r21 = cy * sx;
    let r22 = cy * cx;
    [
        r00 * p[0] + r01 * p[1] + r02 * p[2] + shift[0],
        r10 * p[0] + r11 * p[1] + r12 * p[2] + shift[1],
        r20 * p[0] + r21 * p[1] + r22 * p[2] + shift[2],
    ]
}

#[test]
fn kabsch_align_matches_cpptraj_rms_and_align_within_1e_5() {
    let Some(cpptraj_bin) = cpptraj() else {
        return;
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let topo = multi_molecule_topology(None);
    write_prmtop(&topo, &dir.path().join("sys.prmtop")).expect("write prmtop");

    // Non-symmetric 3D reference coordinates (10 atoms).
    let reference: Vec<[f64; 3]> = vec![
        [0.000, 0.000, 0.000],
        [1.520, 0.110, -0.050],
        [2.310, 1.420, 0.230],
        [3.800, 1.310, -0.180],
        [4.550, 2.590, 0.440],
        [1.920, 2.250, 1.410],
        [5.100, -1.200, 1.350],
        [6.420, -0.650, 1.800],
        [7.150, -1.550, 2.750],
        [-2.100, 3.400, -1.750],
    ];

    // Build 5 frames with varied rigid rotations/translations and internal perturbations,
    // including a large ~175° rotation and a mirror-perturbed frame to test reflection handling.
    let configs: [([f64; 3], [f64; 3], f64, bool); 5] = [
        ([0.45, -0.82, 1.15], [12.3, -7.4, 5.1], 0.0, false),
        ([1.90, 0.65, -2.30], [-18.5, 9.2, -14.7], 0.18, false),
        ([3.05, -0.12, 0.08], [4.0, 22.0, -3.5], 0.35, false),
        ([-1.10, 2.40, 0.77], [-6.2, -11.8, 19.4], 0.55, false),
        ([0.70, -1.50, 2.10], [8.5, 3.3, -9.1], 0.25, true),
    ];

    let trajectory: Vec<Vec<[f64; 3]>> = configs
        .iter()
        .enumerate()
        .map(|(f_idx, &(angles, shift, amp, reflect_z))| {
            reference
                .iter()
                .enumerate()
                .map(|(a_idx, &p)| {
                    let phase = (f_idx * 10 + a_idx + 1) as f64;
                    let perturbed = [
                        p[0] + amp * (phase * 1.13).sin(),
                        p[1] + amp * (phase * 0.79).cos(),
                        (if reflect_z { -p[2] } else { p[2] }) + amp * (phase * 1.61).sin(),
                    ];
                    rigid_transform(perturbed, angles, shift)
                })
                .collect()
        })
        .collect();

    // Write reference and frames at 7-decimal rst7 precision.
    write_inpcrd(
        &Inpcrd {
            title: "reference".into(),
            positions: reference.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        dir.path().join("ref.rst7"),
    )
    .expect("write ref.rst7");
    let frame_files = write_rst7_frames(dir.path(), "frame", &trajectory, None);
    let trajin_block: String = frame_files
        .iter()
        .map(|f| format!("trajin {f}\n"))
        .collect();

    let mut rst_ms = 0.0_f64;
    let mut amber_ms = 0.0_f64;

    // Case 1: Full-atom alignment (@*) via `cpptraj` `rms`.
    let script_full = format!(
        "parm sys.prmtop\n\
         reference ref.rst7\n\
         {trajin_block}\
         rms fit @* reference\n\
         trajout aligned_full.rst7 restart multi\n\
         run\n\
         precision fit 14 8\n\
         writedata rmsd_full.dat fit\n"
    );
    let t_amber = Instant::now();
    run_cpptraj(&cpptraj_bin, dir.path(), &script_full);
    amber_ms += t_amber.elapsed().as_secs_f64() * 1000.0;

    let all_indices: Vec<usize> = (0..reference.len()).collect();
    let t_rst = Instant::now();
    let rust_full = kabsch_align(&trajectory, &reference, &all_indices);
    rst_ms += t_rst.elapsed().as_secs_f64() * 1000.0;
    let cpptraj_rmsd_full = parse_cpptraj_rmsd(&dir.path().join("rmsd_full.dat"));
    assert_eq!(cpptraj_rmsd_full.len(), trajectory.len());

    let tol = 1e-5;
    for (f_idx, (rust_frame, &cpp_rmsd)) in rust_full.iter().zip(&cpptraj_rmsd_full).enumerate() {
        let rust_rmsd = rmsd_over(rust_frame, &reference, &all_indices);
        assert!(
            (rust_rmsd - cpp_rmsd).abs() < tol,
            "full-atom frame {f_idx} RMSD mismatch: rust={rust_rmsd:.8}, cpptraj={cpp_rmsd:.8}"
        );

        let cpp_frame = parse_inpcrd(dir.path().join(format!("aligned_full.rst7.{}", f_idx + 1)))
            .expect("parse cpptraj aligned_full rst7")
            .positions;
        for (a_idx, (r, c)) in rust_frame.iter().zip(&cpp_frame).enumerate() {
            for d in 0..3 {
                assert!(
                    (r[d] - c[d]).abs() < tol,
                    "full-atom frame {f_idx} atom {a_idx} dim {d}: rust={:.8}, cpptraj={:.8}",
                    r[d],
                    c[d]
                );
            }
        }
    }

    // Case 2: Subset alignment (atoms 0..6, AMBER mask @1-6) via `cpptraj` `rms` and `align`.
    let script_subset = format!(
        "parm sys.prmtop\n\
         reference ref.rst7\n\
         {trajin_block}\
         rms fit @1-6 reference\n\
         trajout aligned_subset.rst7 restart multi\n\
         run\n\
         precision fit 14 8\n\
         writedata rmsd_subset.dat fit\n"
    );
    let t_amber = Instant::now();
    run_cpptraj(&cpptraj_bin, dir.path(), &script_subset);
    amber_ms += t_amber.elapsed().as_secs_f64() * 1000.0;

    let script_align = format!(
        "parm sys.prmtop\n\
         reference ref.rst7\n\
         {trajin_block}\
         align @1-6 reference\n\
         trajout aligned_cmd.rst7 restart multi\n\
         run\n"
    );
    run_cpptraj(&cpptraj_bin, dir.path(), &script_align);

    let subset_indices: Vec<usize> = (0..6).collect();
    let t_rst = Instant::now();
    let rust_subset = kabsch_align(&trajectory, &reference, &subset_indices);
    rst_ms += t_rst.elapsed().as_secs_f64() * 1000.0;
    export_timing_json(
        "timing_cpptraj_kabsch.json",
        "Kabsch Alignment (5 frames × 2 masks)",
        rst_ms,
        amber_ms,
    );
    let cpptraj_rmsd_subset = parse_cpptraj_rmsd(&dir.path().join("rmsd_subset.dat"));
    assert_eq!(cpptraj_rmsd_subset.len(), trajectory.len());

    for (f_idx, (rust_frame, &cpp_rmsd)) in rust_subset.iter().zip(&cpptraj_rmsd_subset).enumerate()
    {
        let rust_rmsd = rmsd_over(rust_frame, &reference, &subset_indices);
        assert!(
            (rust_rmsd - cpp_rmsd).abs() < tol,
            "subset frame {f_idx} RMSD mismatch: rust={rust_rmsd:.8}, cpptraj={cpp_rmsd:.8}"
        );

        for prefix in ["aligned_subset.rst7", "aligned_cmd.rst7"] {
            let cpp_frame = parse_inpcrd(dir.path().join(format!("{prefix}.{}", f_idx + 1)))
                .expect("parse cpptraj subset aligned rst7")
                .positions;
            for (a_idx, (r, c)) in rust_frame.iter().zip(&cpp_frame).enumerate() {
                for d in 0..3 {
                    assert!(
                        (r[d] - c[d]).abs() < tol,
                        "subset ({prefix}) frame {f_idx} atom {a_idx} dim {d}: rust={:.8}, cpptraj={:.8}",
                        r[d],
                        c[d]
                    );
                }
            }
        }
    }
}

/// Generate a multi-frame periodic trajectory for `multi_molecule_topology`:
/// - When `wrap_by_atom` is `true`, every atom is individually wrapped into `[0, L_d)`,
///   so molecules start broken across periodic boundaries in frame 0.
/// - When `wrap_by_atom` is `false`, each molecule is wrapped coherently by its
///   anchor atom (like `sander` `iwrap=1`), so molecules are intact in each frame
///   but jump by box vectors between frames.
///
/// Returns `(wrapped_frames, boxes)`.
fn synthetic_periodic_trajectory(
    n_frames: usize,
    npt: bool,
    wrap_by_atom: bool,
) -> (Vec<Vec<[f64; 3]>>, Vec<[f64; 3]>) {
    // Base internal geometries (bond lengths ~1.5 Å, well below half-box).
    let mol1_rel: [[f64; 3]; 6] = [
        [0.00, 0.00, 0.00],
        [1.45, 0.35, 0.20],
        [2.70, 1.10, 0.65],
        [3.95, 1.55, 1.35],
        [5.10, 2.30, 1.95],
        [2.40, 2.35, 1.45],
    ];
    let mol2_rel: [[f64; 3]; 3] = [[0.00, 0.00, 0.00], [1.30, 0.75, -0.30], [2.50, 1.40, 0.45]];

    let mut wrapped_frames = Vec::with_capacity(n_frames);
    let mut boxes = Vec::with_capacity(n_frames);

    for t in 0..n_frames {
        let tf = t as f64;
        let b = if npt {
            [18.0 + 0.15 * tf, 20.0 - 0.10 * tf, 22.0 + 0.12 * tf]
        } else {
            [18.0, 20.0, 22.0]
        };
        boxes.push(b);

        let mut frame = Vec::with_capacity(10);

        let wrap_mol = |atoms: Vec<[f64; 3]>, frame: &mut Vec<[f64; 3]>| {
            if wrap_by_atom {
                for raw in atoms {
                    frame.push([
                        raw[0].rem_euclid(b[0]),
                        raw[1].rem_euclid(b[1]),
                        raw[2].rem_euclid(b[2]),
                    ]);
                }
            } else {
                let shift = [
                    atoms[0][0].rem_euclid(b[0]) - atoms[0][0],
                    atoms[0][1].rem_euclid(b[1]) - atoms[0][1],
                    atoms[0][2].rem_euclid(b[2]) - atoms[0][2],
                ];
                for raw in atoms {
                    frame.push([raw[0] + shift[0], raw[1] + shift[1], raw[2] + shift[2]]);
                }
            }
        };

        // Molecule 1: starts at [16.5, 19.2, 21.3] so atoms straddle x=18, y=20, z=22 in frame 0.
        let m1_origin = [16.5 + 2.1 * tf, 19.2 + 1.8 * tf, 21.3 + 2.3 * tf];
        let m1_atoms: Vec<[f64; 3]> = mol1_rel
            .iter()
            .enumerate()
            .map(|(k, rel)| {
                let phase = (t * 7 + k + 1) as f64;
                [
                    m1_origin[0] + rel[0] + 0.04 * (phase * 0.9).sin(),
                    m1_origin[1] + rel[1] + 0.04 * (phase * 1.3).cos(),
                    m1_origin[2] + rel[2] + 0.04 * (phase * 1.7).sin(),
                ]
            })
            .collect();
        wrap_mol(m1_atoms, &mut frame);

        // Molecule 2: starts at [0.5, 19.4, 10.0] (broken across y=20 in frame 0).
        let m2_origin = [0.5 - 1.9 * tf, 19.4 + 2.4 * tf, 10.0 - 1.7 * tf];
        let m2_atoms: Vec<[f64; 3]> = mol2_rel
            .iter()
            .enumerate()
            .map(|(k, rel)| {
                let phase = (t * 5 + k + 11) as f64;
                [
                    m2_origin[0] + rel[0] + 0.03 * (phase * 1.1).cos(),
                    m2_origin[1] + rel[1] + 0.03 * (phase * 0.7).sin(),
                    m2_origin[2] + rel[2] + 0.03 * (phase * 1.5).cos(),
                ]
            })
            .collect();
        wrap_mol(m2_atoms, &mut frame);

        // Molecule 3 (ion): drifts across all 3 axes.
        let ion_raw = [17.5 + 2.7 * tf, 1.2 - 2.2 * tf, 20.8 + 1.9 * tf];
        frame.push([
            ion_raw[0].rem_euclid(b[0]),
            ion_raw[1].rem_euclid(b[1]),
            ion_raw[2].rem_euclid(b[2]),
        ]);

        wrapped_frames.push(frame);
    }

    (wrapped_frames, boxes)
}

fn bond_distance(frame: &[[f64; 3]], i: usize, j: usize) -> f64 {
    let dx = frame[j][0] - frame[i][0];
    let dy = frame[j][1] - frame[i][1];
    let dz = frame[j][2] - frame[i][2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn assert_unwrap_parity_against_cpptraj(
    label: &str,
    topo: &Topology,
    rust_unwrapped: &[Vec<[f64; 3]>],
    cpptraj_autoimage: &[Vec<[f64; 3]>],
    cpptraj_unwrap: Option<&[Vec<[f64; 3]>]>,
    tol: f64,
) {
    assert_eq!(rust_unwrapped.len(), cpptraj_autoimage.len());

    // 1. Bonded-fragment integrity: every bond length and bond vector in every frame
    //    must match `cpptraj autoimage` (no molecules torn across PBC).
    let mut max_bond_len = 0.0_f64;
    for (t, (rust_f, auto_f)) in rust_unwrapped.iter().zip(cpptraj_autoimage).enumerate() {
        for bond in topo.bonds() {
            let r_dist = bond_distance(rust_f, bond.i, bond.j);
            let c_dist = bond_distance(auto_f, bond.i, bond.j);
            max_bond_len = max_bond_len.max(r_dist);
            assert!(
                (r_dist - c_dist).abs() < tol,
                "{label}: frame {t} bond ({},{}) distance mismatch: rust={r_dist:.6}, cpptraj_autoimage={c_dist:.6}",
                bond.i,
                bond.j
            );
            for d in 0..3 {
                let r_vec = rust_f[bond.j][d] - rust_f[bond.i][d];
                let c_vec = auto_f[bond.j][d] - auto_f[bond.i][d];
                assert!(
                    (r_vec - c_vec).abs() < tol,
                    "{label}: frame {t} bond ({},{}) dim {d} vector mismatch: rust={r_vec:.6}, cpptraj_autoimage={c_vec:.6}",
                    bond.i,
                    bond.j
                );
            }
        }
    }
    assert!(
        max_bond_len < 2.5,
        "{label}: unexpected stretched bond length {max_bond_len:.4} Å"
    );

    // 2. Frame-to-frame coordinate continuity:
    //    - When `cpptraj_unwrap` is provided (NVT, constant box), every atom's step
    //      `pos[t] - pos[t-1]` must match `cpptraj unwrap` within `tol`.
    //    - In NPT (fluctuating box), `cpptraj unwrap` shifts by `k * L_t` (introducing
    //      `k * ΔL` drift when `L_t` changes), whereas `unwrap_system` accumulates
    //      pure Cartesian frame-to-frame steps; assert every atom step stays small
    //      (no periodic boundary jumps across frames).
    for t in 1..rust_unwrapped.len() {
        for a in 0..topo.n_atoms() {
            for d in 0..3 {
                let r_step = rust_unwrapped[t][a][d] - rust_unwrapped[t - 1][a][d];
                if let Some(cpp_u) = cpptraj_unwrap {
                    let c_step = cpp_u[t][a][d] - cpp_u[t - 1][a][d];
                    assert!(
                        (r_step - c_step).abs() < tol,
                        "{label}: frame {t} atom {a} dim {d} step mismatch: rust={r_step:.6}, cpptraj_unwrap={c_step:.6}"
                    );
                } else {
                    assert!(
                        r_step.abs() < 4.0,
                        "{label}: frame {t} atom {a} dim {d} had periodic jump: step={r_step:.6}"
                    );
                }
            }
        }
    }
}

fn load_cpptraj_multi_rst7(dir: &Path, prefix: &str, n_frames: usize) -> Vec<Vec<[f64; 3]>> {
    (1..=n_frames)
        .map(|idx| {
            parse_inpcrd(dir.join(format!("{prefix}.{idx}")))
                .expect("parse cpptraj output rst7")
                .positions
        })
        .collect()
}

#[test]
fn unwrap_system_matches_cpptraj_unwrap_and_autoimage_orthorhombic() {
    let Some(cpptraj_bin) = cpptraj() else {
        return;
    };

    // Cover both molecule-wrapped (sander iwrap=1 style, plain autoimage/unwrap)
    // and atom-wrapped (broken covalent bonds across PBC in frame 0, requiring
    // `fiximagedbonds` in cpptraj) across NVT and NPT orthorhombic boxes.
    let cases = [
        ("nvt_mol_wrapped", false, false),
        ("npt_mol_wrapped", true, false),
        ("nvt_atom_wrapped", false, true),
        ("npt_atom_wrapped", true, true),
    ];

    let mut rst_ms = 0.0_f64;
    let mut amber_ms = 0.0_f64;

    for (label, npt, wrap_by_atom) in cases {
        let dir = tempfile::tempdir().expect("tempdir");
        let (wrapped_frames, boxes) = synthetic_periodic_trajectory(12, npt, wrap_by_atom);
        let topo = multi_molecule_topology(Some(boxes[0]));
        write_prmtop(&topo, &dir.path().join("sys.prmtop")).expect("write prmtop");

        let frame_files = write_rst7_frames(dir.path(), "wrapped", &wrapped_frames, Some(&boxes));
        let trajin_block: String = frame_files
            .iter()
            .map(|f| format!("trajin {f}\n"))
            .collect();

        let pre_fix = if wrap_by_atom { "fiximagedbonds\n" } else { "" };

        let script_autoimage = format!(
            "parm sys.prmtop\n\
             {trajin_block}\
             {pre_fix}\
             autoimage\n\
             trajout autoimage.rst7 restart multi\n\
             run\n"
        );
        run_cpptraj(&cpptraj_bin, dir.path(), &script_autoimage);

        let script_unwrap = format!(
            "parm sys.prmtop\n\
             {trajin_block}\
             {pre_fix}\
             unwrap\n\
             trajout unwrapped.rst7 restart multi\n\
             run\n"
        );
        let t_amber = Instant::now();
        run_cpptraj(&cpptraj_bin, dir.path(), &script_unwrap);
        amber_ms += t_amber.elapsed().as_secs_f64() * 1000.0;

        let t_rst = Instant::now();
        let rust_unwrapped =
            unwrap_system(&wrapped_frames, &boxes, None, Some(&topo)).expect("unwrap_system");
        rst_ms += t_rst.elapsed().as_secs_f64() * 1000.0;
        let cpp_autoimage =
            load_cpptraj_multi_rst7(dir.path(), "autoimage.rst7", wrapped_frames.len());
        let cpp_unwrap =
            load_cpptraj_multi_rst7(dir.path(), "unwrapped.rst7", wrapped_frames.len());

        assert_unwrap_parity_against_cpptraj(
            label,
            &topo,
            &rust_unwrapped,
            &cpp_autoimage,
            if npt { None } else { Some(&cpp_unwrap) },
            1e-5,
        );
    }

    export_timing_json(
        "timing_cpptraj_unwrap.json",
        "PBC Unwrapping (12 frames × 4 cases)",
        rst_ms,
        amber_ms,
    );
}

#[test]
fn unwrap_dcd_matches_cpptraj_unwrap_and_autoimage() {
    let Some(cpptraj_bin) = cpptraj() else {
        return;
    };

    // Test NVT molecule-wrapped DCD against both `cpptraj autoimage` and `cpptraj unwrap`,
    // and NPT atom-wrapped DCD (broken frame-0 covalent bonds) against `cpptraj fiximagedbonds` + `autoimage`.
    for (label, npt, wrap_by_atom) in [
        ("unwrap_dcd_nvt_mol", false, false),
        ("unwrap_dcd_npt_atom", true, true),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (wrapped_frames, boxes) = synthetic_periodic_trajectory(12, npt, wrap_by_atom);
        let topo = multi_molecule_topology(Some(boxes[0]));
        write_prmtop(&topo, &dir.path().join("sys.prmtop")).expect("write prmtop");

        let dcd_path = dir.path().join("traj.dcd");
        let frame_files = write_rst7_frames(dir.path(), "wrapped", &wrapped_frames, Some(&boxes));
        let trajin_rst7: String = frame_files
            .iter()
            .map(|f| format!("trajin {f}\n"))
            .collect();
        let script_make_dcd = format!(
            "parm sys.prmtop\n\
             {trajin_rst7}\
             trajout traj.dcd charmm\n\
             run\n"
        );
        run_cpptraj(&cpptraj_bin, dir.path(), &script_make_dcd);

        let pre_fix = if wrap_by_atom { "fiximagedbonds\n" } else { "" };

        let script_autoimage = format!(
            "parm sys.prmtop\n\
             trajin traj.dcd\n\
             {pre_fix}\
             autoimage\n\
             trajout dcd_autoimage.rst7 restart multi\n\
             run\n"
        );
        run_cpptraj(&cpptraj_bin, dir.path(), &script_autoimage);

        let script_unwrap = format!(
            "parm sys.prmtop\n\
             trajin traj.dcd\n\
             {pre_fix}\
             unwrap\n\
             trajout dcd_unwrap.rst7 restart multi\n\
             run\n"
        );
        run_cpptraj(&cpptraj_bin, dir.path(), &script_unwrap);

        let rust_dcd =
            unwrap_dcd(&dcd_path, FrameRange::default(), None, Some(&topo)).expect("unwrap_dcd");
        let cpp_autoimage =
            load_cpptraj_multi_rst7(dir.path(), "dcd_autoimage.rst7", wrapped_frames.len());
        let cpp_unwrap =
            load_cpptraj_multi_rst7(dir.path(), "dcd_unwrap.rst7", wrapped_frames.len());

        // DCD stores coordinates as f32; allow 1e-4 Å for float32 rounding.
        assert_unwrap_parity_against_cpptraj(
            label,
            &topo,
            &rust_dcd.positions,
            &cpp_autoimage,
            if npt { None } else { Some(&cpp_unwrap) },
            1e-4,
        );
    }
}

/// Write a standard little-endian CHARMM DCD trajectory with orthorhombic unit cells.
fn write_charmm_dcd(
    path: &Path,
    frames: &[Vec<[f64; 3]>],
    boxes: &[[f64; 3]],
) -> std::io::Result<()> {
    assert_eq!(frames.len(), boxes.len());
    assert!(!frames.is_empty());
    let n_frames = frames.len();
    let n_atoms = frames[0].len();

    let mut w = BufWriter::new(File::create(path)?);

    // Block 1: 84-byte CHARMM DCD header
    w.write_all(&84i32.to_le_bytes())?;
    w.write_all(b"CORD")?;
    w.write_all(&(n_frames as i32).to_le_bytes())?; // n_frames
    w.write_all(&1i32.to_le_bytes())?; // start_timestep
    w.write_all(&1i32.to_le_bytes())?; // timestep_interval
    w.write_all(&(n_frames as i32).to_le_bytes())?; // n_timesteps
    for _ in 0..5 {
        w.write_all(&0i32.to_le_bytes())?; // unused + n_fixed
    }
    w.write_all(&1.0f32.to_le_bytes())?; // timestep (AKMA)
    w.write_all(&1i32.to_le_bytes())?; // has_unit_cell = 1
    for _ in 0..8 {
        w.write_all(&0i32.to_le_bytes())?; // padding
    }
    w.write_all(&24i32.to_le_bytes())?; // CHARMM version 24
    w.write_all(&84i32.to_le_bytes())?;

    // Block 2: Title block (1 × 80-byte title)
    let title_block_size = 4i32 + 80i32;
    w.write_all(&title_block_size.to_le_bytes())?;
    w.write_all(&1i32.to_le_bytes())?;
    let mut title = [b' '; 80];
    let text = b"REMARKS rst-core cpptraj throughput benchmark";
    title[..text.len()].copy_from_slice(text);
    w.write_all(&title)?;
    w.write_all(&title_block_size.to_le_bytes())?;

    // Block 3: Number of atoms
    w.write_all(&4i32.to_le_bytes())?;
    w.write_all(&(n_atoms as i32).to_le_bytes())?;
    w.write_all(&4i32.to_le_bytes())?;

    let coord_block_bytes = (n_atoms * 4) as i32;
    for (frame, box_dims) in frames.iter().zip(boxes.iter()) {
        assert_eq!(frame.len(), n_atoms);
        // Unit cell block: 6 × f64 = 48 bytes (a, gamma, b, beta, alpha, c)
        w.write_all(&48i32.to_le_bytes())?;
        for &val in &[box_dims[0], 90.0, box_dims[1], 90.0, 90.0, box_dims[2]] {
            w.write_all(&val.to_le_bytes())?;
        }
        w.write_all(&48i32.to_le_bytes())?;

        // X, Y, Z coordinate blocks (f32)
        for dim in 0..3 {
            w.write_all(&coord_block_bytes.to_le_bytes())?;
            for pos in frame {
                w.write_all(&(pos[dim] as f32).to_le_bytes())?;
            }
            w.write_all(&coord_block_bytes.to_le_bytes())?;
        }
    }
    w.flush()
}

/// Build a periodic orthorhombic topology with `n_mols` linear 4-atom molecules
/// (`4 * n_mols` total atoms).
fn throughput_topology(n_mols: usize, box_dims: [f64; 3]) -> Topology {
    let mut b = TopologyBuilder::new("cpptraj_throughput_sys");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.1)]));
    let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });

    for m in 0..n_mols {
        b.add_residue("MOL");
        let base = m * 4;
        for k in 0..4 {
            b.add_atom(Atom {
                name: format!("C{}", k + 1),
                amber_type: "CT".into(),
                lj_type: 0,
                charge: 0.0,
                atomic_number: 6,
                mass: 12.01,
                radius: 1.7,
                screen: 0.72,
            });
        }
        b.add_bond(Bond {
            i: base,
            j: base + 1,
            ty: bt,
        });
        b.add_bond(Bond {
            i: base + 1,
            j: base + 2,
            ty: bt,
        });
        b.add_bond(Bond {
            i: base + 2,
            j: base + 3,
            ty: bt,
        });
    }

    b.set_box(Some(BoxInfo {
        beta: 90.0,
        dimensions: box_dims,
        last_solute_residue: n_mols,
        atoms_per_molecule: vec![4; n_mols],
        first_solvent_molecule: n_mols + 1,
        num_extra_points: 0,
    }));

    b.build().expect("build throughput topology")
}

/// Generate a deterministic periodic orthorhombic trajectory for `n_mols` 4-atom
/// molecules with smooth drift across periodic boundaries.
fn synthetic_throughput_trajectory(
    n_frames: usize,
    n_mols: usize,
    box_dims: [f64; 3],
) -> (Vec<Vec<[f64; 3]>>, Vec<[f64; 3]>) {
    let mol_rel: [[f64; 3]; 4] = [
        [0.00, 0.00, 0.00],
        [1.45, 0.25, 0.10],
        [2.75, 0.90, 0.45],
        [4.05, 1.35, 1.05],
    ];
    let n_atoms = n_mols * 4;
    let boxes = vec![box_dims; n_frames];
    let mut frames = Vec::with_capacity(n_frames);

    for t in 0..n_frames {
        let tf = t as f64;
        let mut frame = Vec::with_capacity(n_atoms);
        for m in 0..n_mols {
            let mf = m as f64;
            let origin = [
                (mf * 3.7 + 0.65 * tf).rem_euclid(box_dims[0]),
                (mf * 5.3 - 0.55 * tf).rem_euclid(box_dims[1]),
                (mf * 7.1 + 0.45 * tf).rem_euclid(box_dims[2]),
            ];
            for (k, rel) in mol_rel.iter().enumerate() {
                let phase = 0.05 * tf + 0.13 * mf + 0.7 * (k as f64);
                frame.push([
                    origin[0] + rel[0] + 0.05 * phase.sin(),
                    origin[1] + rel[1] + 0.05 * phase.cos(),
                    origin[2] + rel[2] + 0.05 * (phase * 1.3).sin(),
                ]);
            }
        }
        frames.push(frame);
    }

    (frames, boxes)
}

#[test]
fn parse_cpptraj_trajectory_process_ms_reads_ambertools_format() {
    let sample = "\
TIME: Total execution time: 0.2701 seconds.
TIME:\t\tTrajectory Process : 0.1234 s ( 45.67%)
TIME:\t\tAction Setup       : 0.0010 s (  0.37%)
";
    let ms = parse_cpptraj_trajectory_process_ms(sample).expect("parse Trajectory Process");
    assert!((ms - 123.4).abs() < 1e-9, "expected 123.4 ms, got {ms}");
    assert!(parse_cpptraj_trajectory_process_ms("no timing lines here").is_none());
}

#[test]
fn cpptraj_throughput_benchmark() {
    let Some(cpptraj_bin) = cpptraj() else {
        return;
    };

    const N_FRAMES: usize = 500;
    const N_MOLS: usize = 250;
    const N_ATOMS: usize = N_MOLS * 4;
    let box_dims = [45.0, 45.0, 45.0];

    let dir = tempfile::tempdir().expect("tempdir");
    let topo = throughput_topology(N_MOLS, box_dims);
    write_prmtop(&topo, &dir.path().join("sys.prmtop")).expect("write prmtop");

    let (frames, boxes) = synthetic_throughput_trajectory(N_FRAMES, N_MOLS, box_dims);
    let dcd_path = dir.path().join("traj.dcd");
    write_charmm_dcd(&dcd_path, &frames, &boxes).expect("write traj.dcd");

    // 1. Kabsch alignment: 500 frames × 1,000 atoms
    let reference = frames[0].clone();
    let all_indices: Vec<usize> = (0..N_ATOMS).collect();
    let t_rst_kabsch = Instant::now();
    let aligned = kabsch_align(&frames, &reference, &all_indices);
    let rst_kabsch_ms = t_rst_kabsch.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(aligned.len(), N_FRAMES);

    let script_kabsch = "\
parm sys.prmtop
trajin traj.dcd
rms first @*
run
";
    let t_amber_kabsch = Instant::now();
    let stdout_kabsch = run_cpptraj(&cpptraj_bin, dir.path(), script_kabsch);
    let amber_kabsch_e2e_ms = t_amber_kabsch.elapsed().as_secs_f64() * 1000.0;
    let amber_kabsch_kernel_ms = parse_cpptraj_trajectory_process_ms(&stdout_kabsch)
        .expect("cpptraj stdout missing TIME: Trajectory Process for rms");

    // 2. PBC unwrapping: 500 frames × 1,000 atoms
    let t_rst_unwrap = Instant::now();
    let unwrapped = unwrap_system(&frames, &boxes, None, Some(&topo)).expect("unwrap_system");
    let rst_unwrap_ms = t_rst_unwrap.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(unwrapped.len(), N_FRAMES);

    let script_unwrap = "\
parm sys.prmtop
trajin traj.dcd
unwrap
run
";
    let t_amber_unwrap = Instant::now();
    let stdout_unwrap = run_cpptraj(&cpptraj_bin, dir.path(), script_unwrap);
    let amber_unwrap_e2e_ms = t_amber_unwrap.elapsed().as_secs_f64() * 1000.0;
    let amber_unwrap_kernel_ms = parse_cpptraj_trajectory_process_ms(&stdout_unwrap)
        .expect("cpptraj stdout missing TIME: Trajectory Process for unwrap");

    eprintln!(
        "cpptraj throughput ({N_FRAMES} frames x {N_ATOMS} atoms): \
         kabsch rst={rst_kabsch_ms:.2} ms vs cpptraj kernel={amber_kabsch_kernel_ms:.2} ms (e2e={amber_kabsch_e2e_ms:.2} ms) | \
         unwrap rst={rst_unwrap_ms:.2} ms vs cpptraj kernel={amber_unwrap_kernel_ms:.2} ms (e2e={amber_unwrap_e2e_ms:.2} ms)"
    );

    if let Some(out_dir) = std::env::var_os("RST_VALIDATION_OUT") {
        let out_dir = PathBuf::from(out_dir);
        std::fs::create_dir_all(&out_dir).expect("create RST_VALIDATION_OUT directory");
        let json = format!(
            "{{\n\
               \"kabsch\": {{\n\
                 \"label\": \"Kabsch Alignment ({N_FRAMES} frames × 1,000 atoms)\",\n\
                 \"n_frames\": {N_FRAMES},\n\
                 \"n_atoms\": {N_ATOMS},\n\
                 \"rst_kernel_ms\": {rst_kabsch_ms:.3},\n\
                 \"amber_kernel_ms\": {amber_kabsch_kernel_ms:.3},\n\
                 \"amber_e2e_ms\": {amber_kabsch_e2e_ms:.3}\n\
               }},\n\
               \"unwrap\": {{\n\
                 \"label\": \"PBC Unwrapping ({N_FRAMES} frames × 1,000 atoms)\",\n\
                 \"n_frames\": {N_FRAMES},\n\
                 \"n_atoms\": {N_ATOMS},\n\
                 \"rst_kernel_ms\": {rst_unwrap_ms:.3},\n\
                 \"amber_kernel_ms\": {amber_unwrap_kernel_ms:.3},\n\
                 \"amber_e2e_ms\": {amber_unwrap_e2e_ms:.3}\n\
               }}\n\
             }}\n"
        );
        std::fs::write(out_dir.join("timing_cpptraj_throughput.json"), json)
            .expect("write timing_cpptraj_throughput.json");
    }
}
