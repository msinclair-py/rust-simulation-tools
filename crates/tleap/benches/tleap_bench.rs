//! Criterion benchmarks for `rst-tleap` (force-field loading, PDB loading, solvation, ion placement, topology build).
//!
//! Run with: `cargo bench -p rst-tleap --bench tleap_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rst_tleap::{IonCount, SystemBuilder};
use std::hint::black_box;
use std::path::Path;

fn fixture_path(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn bench_tleap(c: &mut Criterion) {
    let mut group = c.benchmark_group("tleap");
    group.sample_size(10);

    // 1. Force-field loading (ff19SB + OPC water)
    group.bench_function("load_ff19sb_opc", |b| {
        b.iter(|| {
            let mut builder = SystemBuilder::new();
            builder.load_protein_ff19sb().unwrap();
            builder.load_water_opc().unwrap();
            black_box(builder)
        });
    });

    // Shared builder for downstream stages
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    builder.load_water_opc().unwrap();

    // 2. Load + parameterize peptide and all-residues fixtures
    for (name, rel) in [
        ("peptide", "tests/fixtures/ff19sb_peptide/peptide.pdb"),
        (
            "all_residues",
            "tests/fixtures/ff19sb_all_residues/all_residues.pdb",
        ),
        (
            "solvated_peptide",
            "tests/fixtures/solvated_peptide/solvated.pdb",
        ),
    ] {
        let path = fixture_path(rel);
        group.bench_with_input(
            BenchmarkId::new("load_and_parameterize", name),
            &path,
            |b, path| {
                b.iter(|| {
                    let sys = builder.load_pdb(black_box(path)).unwrap();
                    builder.parameterize(black_box(&sys), name).unwrap()
                });
            },
        );
    }

    // 3. Solvate + neutralize ions on peptide
    let peptide_path = fixture_path("tests/fixtures/ff19sb_peptide/peptide.pdb");
    let peptide_sys = builder.load_pdb(&peptide_path).unwrap();
    group.bench_function("solvate_box_10A_peptide", |b| {
        b.iter(|| {
            let mut sys = peptide_sys.clone();
            builder.solvate_box(&mut sys, 10.0, 1.0).unwrap();
            black_box(sys)
        });
    });

    let mut solvated_sys = peptide_sys.clone();
    builder.solvate_box(&mut solvated_sys, 10.0, 1.0).unwrap();
    group.bench_function("add_ions_neutralize_peptide", |b| {
        b.iter(|| {
            let mut sys = solvated_sys.clone();
            builder
                .add_ions(&mut sys, "Na+", IonCount::Neutralize)
                .unwrap();
            black_box(sys)
        });
    });

    group.finish();
}

criterion_group!(benches, bench_tleap);
criterion_main!(benches);
