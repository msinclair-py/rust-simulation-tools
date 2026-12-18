//! Criterion benchmarks for `rst-mm` (bonded + nonbonded energy/forces, GB igb=1/2/5/8 energy/forces).
//!
//! Run with: `cargo bench -p rst-mm --bench mm_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_mm::gb::{compute_gb_energy, compute_gb_energy_forces, GbModel, GbParams};
use rst_mm::MmModel;
use std::hint::black_box;
use std::path::Path;

fn fixture_path(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn bench_mm_real_fixtures(c: &mut Criterion) {
    let mut group = c.benchmark_group("mm_real");

    let top = parse_prmtop(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.prmtop",
    ))
    .unwrap();
    let inpcrd = parse_inpcrd(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.inpcrd",
    ))
    .unwrap();
    let coords = inpcrd.positions;
    let n_atoms = top.n_atoms();
    let model = MmModel::new(&top);

    group.throughput(Throughput::Elements(n_atoms as u64));

    group.bench_function(format!("mm_model_new_{n_atoms}at"), |b| {
        b.iter(|| MmModel::new(black_box(&top)));
    });

    group.bench_function(format!("mm_energy_{n_atoms}at"), |b| {
        b.iter(|| model.energy(black_box(&top), black_box(&coords)));
    });

    group.bench_function(format!("mm_energy_forces_{n_atoms}at"), |b| {
        let mut forces = vec![[0.0; 3]; n_atoms];
        b.iter(|| {
            forces.fill([0.0; 3]);
            model.energy_forces(black_box(&top), black_box(&coords), black_box(&mut forces))
        });
    });

    for (label, gb_model) in [
        ("igb1_hct", GbModel::Hct),
        ("igb2_obc1", GbModel::ObcI),
        ("igb5_obc2", GbModel::ObcII),
        ("igb8_neck2", GbModel::GbNeck2),
    ] {
        let params = GbParams::for_model(gb_model);
        group.bench_with_input(
            BenchmarkId::new(format!("gb_energy_{n_atoms}at"), label),
            &params,
            |b, params| {
                b.iter(|| compute_gb_energy(black_box(&top), black_box(&coords), params));
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("gb_energy_forces_{n_atoms}at"), label),
            &params,
            |b, params| {
                let mut forces = vec![[0.0; 3]; n_atoms];
                b.iter(|| {
                    forces.fill([0.0; 3]);
                    compute_gb_energy_forces(
                        black_box(&top),
                        black_box(&coords),
                        params,
                        black_box(&mut forces),
                    )
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_mm_real_fixtures);
criterion_main!(benches);
