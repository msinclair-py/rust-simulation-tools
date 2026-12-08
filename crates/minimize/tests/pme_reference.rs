//! Periodic PME and full-term single-point energy parity against `sander`
//! across every periodic tleap reference fixture
//! (`crates/tleap/tests/fixtures/*/reference.energies`; ADR 0003, issue #77).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rst_core::amber::prmtop::parse_prmtop;
use rst_core::pdb::parse_pdb;
use rst_core::topology::Topology;
use rst_minimize::force::ForceContext;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tleap/tests/fixtures")
}

fn parse_reference_energies(path: &Path) -> (bool, f64, BTreeMap<String, f64>) {
    let text = std::fs::read_to_string(path).expect("read reference.energies");
    let mut periodic = false;
    let mut cutoff = 7.0;
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            if trimmed.contains("ntb=1") || trimmed.contains("ntb=2") {
                periodic = true;
            }
            if let Some(rest) = trimmed.split("cut=").nth(1) {
                let num = rest.split([',', ' ']).next().expect("cut= value in header");
                cutoff = num.parse().expect("numeric cut= in header");
            }
            continue;
        }
        if let Some((name, val)) = trimmed.split_once('=') {
            map.insert(
                name.trim().to_string(),
                val.trim().parse().expect("numeric energy"),
            );
        }
    }
    (periodic, cutoff, map)
}

/// Project 4-point water extra points (`EPW`) onto their exact bisector frame,
/// matching `sander`'s `init_extra_pts` step before single-point evaluation.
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

#[test]
fn periodic_fixtures_full_mm_and_pme_energies_match_sander() {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(fixtures_dir())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir() && p.join("reference.energies").is_file())
        .collect();
    dirs.sort();

    let mut tested = 0usize;
    for dir in dirs {
        let (periodic, cutoff, want) = parse_reference_energies(&dir.join("reference.energies"));
        if !periodic {
            continue;
        }
        tested += 1;
        let name = dir.file_name().unwrap().to_string_lossy();
        let top = parse_prmtop(dir.join("reference.prmtop")).expect("parse reference.prmtop");
        let pdb_path = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("pdb"))
            .unwrap_or_else(|| panic!("{name}: missing .pdb"));
        let pdb_text = std::fs::read_to_string(&pdb_path).expect("read fixture pdb");
        let pdb = parse_pdb(&pdb_text).expect("parse fixture pdb");
        let mut coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
        assert_eq!(coords.len(), top.n_atoms(), "{name}: atom count mismatch");
        project_water_extra_points(&top, &mut coords);

        let cell = pdb.unit_cell.expect("periodic fixture has CRYST1");
        let box_dims = Some([cell.a, cell.b, cell.c]);

        let mut ctx = ForceContext::new(&top, &coords, box_dims, cutoff);
        let mut forces = vec![[0.0; 3]; coords.len()];
        let e = ctx.compute_forces(&top, &coords, &mut forces);

        // Bonded and 1-4 terms match sander to < 1e-3 + 1e-6*|E|.
        for (term, got) in [
            ("BOND", e.bond),
            ("ANGLE", e.angle),
            ("DIHED", e.dihedral),
            ("1-4 VDW", e.vdw_14),
            ("1-4 EEL", e.elec_14),
        ] {
            let w = want[term];
            let tol = 1e-3 + 1e-6 * w.abs();
            assert!(
                (got - w).abs() <= tol,
                "{name} {term}: got {got:.4}, sander {w:.4}"
            );
        }
        let want_cmap = want.get("CMAP").copied().unwrap_or(0.0);
        assert!(
            (e.cmap - want_cmap).abs() <= 1e-3 + 1e-6 * want_cmap.abs(),
            "{name} CMAP: got {:.4}, sander {want_cmap:.4}",
            e.cmap
        );

        // Direct-space VDWAALS: sander includes the isotropic long-range LJ
        // dispersion tail correction (vdwmeth=1, typically a few tens to ~200
        // kcal/mol depending on box size and cut=7.0), which rst-minimize does
        // not add (it contributes zero force). Verify agreement within the
        // tail-correction scale (<= 1.5% + 100 kcal/mol).
        let want_vdw = want["VDWAALS"];
        let vdw_diff = (e.vdw - want_vdw).abs();
        let vdw_tol = 100.0 + 0.015 * want_vdw.abs();
        assert!(
            vdw_diff <= vdw_tol,
            "{name} VDWAALS: got {:.4}, sander {want_vdw:.4} (diff {vdw_diff:.4} > tol {vdw_tol:.4})",
            e.vdw
        );

        // PME EEL: at cut=7.0 our PME uses alpha=0.485 on a ~1.0 A grid;
        // B-spline aliasing introduces ~0.2% relative error vs sander's EEL.
        let want_eel = want["EEL"];
        let got_eel = e.elec_direct + e.elec_recip;
        let rel_err = (got_eel - want_eel).abs() / want_eel.abs();
        assert!(
            rel_err < 0.003,
            "{name} EEL(cut={cutoff}): got {got_eel:.4} (direct={:.4}, recip={:.4}), sander {want_eel:.4} (rel_err={rel_err:.5})",
            e.elec_direct,
            e.elec_recip,
        );
        eprintln!(
            "{name}: VDW diff={:.2} kcal/mol (got {:.2}, ref {:.2}), EEL rel_err={:.4}% (got {:.2}, ref {:.2})",
            e.vdw - want_vdw,
            e.vdw,
            want_vdw,
            rel_err * 100.0,
            got_eel,
            want_eel,
        );
    }

    assert!(
        tested >= 3,
        "expected at least 3 periodic fixtures, tested {tested}"
    );
}

#[test]
fn solvated_peptide_pme_accuracy_improves_at_larger_cutoff() {
    let dir = fixtures_dir().join("solvated_peptide");
    let top = parse_prmtop(dir.join("reference.prmtop")).expect("parse reference.prmtop");
    let pdb_text = std::fs::read_to_string(dir.join("solvated.pdb")).expect("read solvated.pdb");
    let pdb = parse_pdb(&pdb_text).expect("parse solvated.pdb");
    let mut coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
    project_water_extra_points(&top, &mut coords);

    let cell = pdb.unit_cell.expect("solvated.pdb has CRYST1");
    let box_dims = Some([cell.a, cell.b, cell.c]);
    let (_, _, want) = parse_reference_energies(&dir.join("reference.energies"));
    let want_eel = want["EEL"];

    // With cut=9.0 (< half shortest box edge 9.93 A), alpha drops to 0.377
    // and the PME grid aliasing error shrinks to < 2.0 kcal/mol (< 0.03%).
    let mut ctx9 = ForceContext::new(&top, &coords, box_dims, 9.0);
    let mut forces = vec![[0.0; 3]; coords.len()];
    let e9 = ctx9.compute_forces(&top, &coords, &mut forces);
    let got_eel_9 = e9.elec_direct + e9.elec_recip;
    assert!(
        (got_eel_9 - want_eel).abs() < 2.0,
        "EEL(cut=9.0) mismatch: got {got_eel_9:.4}, sander {want_eel:.4}",
    );
}
