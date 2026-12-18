//! Criterion benchmarks for `rst-am1` (AM1 SCF, analytical gradient, geometry optimization).
//!
//! Run with: `cargo bench -p rst-am1 --bench am1_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rst_am1::{compute_am1, compute_am1_gradient, optimize_am1_geometry, Am1OptConfig};
use std::hint::black_box;
use std::path::Path;

fn load_mol2_atoms(rel_path: &str) -> (Vec<u8>, Vec<[f64; 3]>) {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join(rel_path);
    let content = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut in_atoms = false;
    let mut z = Vec::new();
    let mut coords = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("@<TRIPOS>ATOM") {
            in_atoms = true;
            continue;
        }
        if trimmed.starts_with("@<TRIPOS>") {
            in_atoms = false;
            continue;
        }
        if !in_atoms || trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 6 {
            continue;
        }
        let elem = parts[1]
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .collect::<String>()
            .to_uppercase();
        let atomic_num = match elem.as_str() {
            "H" => 1,
            "C" => 6,
            "N" => 7,
            "O" => 8,
            "F" => 9,
            "P" => 15,
            "S" => 16,
            "CL" => 17,
            _ => panic!("unexpected element {elem}"),
        };
        let x: f64 = parts[2].parse().unwrap();
        let y: f64 = parts[3].parse().unwrap();
        let zc: f64 = parts[4].parse().unwrap();
        z.push(atomic_num);
        coords.push([x, y, zc]);
    }
    (z, coords)
}

/// Build a linear alkane C_n H_{2n+2} with realistic tetrahedral geometry to test O(N^3) SCF scaling.
fn build_alkane(n_carbons: usize) -> (Vec<u8>, Vec<[f64; 3]>) {
    let mut z = Vec::with_capacity(3 * n_carbons + 2);
    let mut coords = Vec::with_capacity(3 * n_carbons + 2);
    let cc = 1.54_f64;
    let ch = 1.09_f64;
    let half_angle = (109.47_f64 / 2.0).to_radians();
    let dx = cc * half_angle.sin();
    let dy = cc * half_angle.cos();

    for i in 0..n_carbons {
        let x = i as f64 * dx;
        let y = if i % 2 == 0 { 0.0 } else { dy };
        z.push(6);
        coords.push([x, y, 0.0]);
        let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
        // Two CH2 hydrogens out of plane
        z.push(1);
        coords.push([x, y + sign * ch * 0.577, ch * 0.816]);
        z.push(1);
        coords.push([x, y + sign * ch * 0.577, -ch * 0.816]);
    }
    // Terminal hydrogens
    z.push(1);
    coords.push([-ch * 0.816, dy * 0.5, 0.0]);
    let last_x = (n_carbons - 1) as f64 * dx;
    let last_y = if (n_carbons - 1).is_multiple_of(2) {
        0.0
    } else {
        dy
    };
    let end_sign = if (n_carbons - 1).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    z.push(1);
    coords.push([last_x + ch * 0.816, last_y + end_sign * ch * 0.577, 0.0]);

    (z, coords)
}

fn bench_am1_scf(c: &mut Criterion) {
    let mut group = c.benchmark_group("am1_scf");

    let fixtures = [
        (
            "methanol_6at",
            "../../tests/antechamber_validation/amber_methanol/methanol.mol2",
        ),
        (
            "acetic_acid_8at",
            "../../tests/antechamber_validation/amber_acetic_acid/acetic_acid.mol2",
        ),
        (
            "benzene_12at",
            "../../tests/antechamber_validation/amber_benzene/benzene.mol2",
        ),
        (
            "aspirin_21at",
            "../tleap/tests/fixtures/gaff2_ligand/aspirin.mol2",
        ),
    ];

    for (name, rel) in fixtures {
        let (z, coords) = load_mol2_atoms(rel);
        group.bench_with_input(
            BenchmarkId::new("single_point", name),
            &(&z, &coords),
            |b, &(z, coords)| {
                b.iter(|| compute_am1(black_box(z), black_box(coords), 0, None).unwrap());
            },
        );
    }

    // Scaling with larger organic molecules (n-octane 26at, n-hexadecane 50at)
    group.sample_size(10);
    for (name, n_c) in [
        ("octane_26at", 8usize),
        ("dodecane_38at", 12),
        ("hexadecane_50at", 16),
    ] {
        let (z, coords) = build_alkane(n_c);
        group.bench_with_input(
            BenchmarkId::new("alkane_scaling", name),
            &(&z, &coords),
            |b, &(z, coords)| {
                b.iter(|| compute_am1(black_box(z), black_box(coords), 0, None).unwrap());
            },
        );
    }

    group.finish();
}

fn bench_am1_gradient(c: &mut Criterion) {
    let mut group = c.benchmark_group("am1_gradient");
    group.sample_size(20);

    for (name, rel) in [
        (
            "benzene_12at",
            "../../tests/antechamber_validation/amber_benzene/benzene.mol2",
        ),
        (
            "aspirin_21at",
            "../tleap/tests/fixtures/gaff2_ligand/aspirin.mol2",
        ),
    ] {
        let (z, coords) = load_mol2_atoms(rel);
        group.bench_with_input(
            BenchmarkId::new("analytic_grad", name),
            &(&z, &coords),
            |b, &(z, coords)| {
                b.iter(|| compute_am1_gradient(black_box(z), black_box(coords), 0, None).unwrap());
            },
        );
    }

    group.finish();
}

fn bench_am1_optimize(c: &mut Criterion) {
    let mut group = c.benchmark_group("am1_optimize");
    group.sample_size(10);

    for (name, rel) in [
        (
            "benzene_12at",
            "../../tests/antechamber_validation/amber_benzene/benzene.mol2",
        ),
        (
            "aspirin_21at",
            "../tleap/tests/fixtures/gaff2_ligand/aspirin.mol2",
        ),
    ] {
        let (z, coords) = load_mol2_atoms(rel);
        let cfg = Am1OptConfig::default();
        group.bench_with_input(
            BenchmarkId::new("geom_opt", name),
            &(&z, &coords, &cfg),
            |b, &(z, coords, cfg)| {
                b.iter(|| {
                    optimize_am1_geometry(black_box(z), black_box(coords), 0, Some(cfg.clone()))
                        .unwrap()
                });
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_am1_scf,
    bench_am1_gradient,
    bench_am1_optimize
);
criterion_main!(benches);
