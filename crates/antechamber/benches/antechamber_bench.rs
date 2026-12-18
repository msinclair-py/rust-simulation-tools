//! Criterion benchmarks for `rst-antechamber` (GAFF2 typing, Gasteiger, AM1-BCC, parmchk2).
//!
//! Run with: `cargo bench -p rst-antechamber --bench antechamber_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rst_antechamber::{
    generate_frcmod, parameterize_mol2, AntechamberConfig, ChargeMethod, Parmchk2Config,
};
use std::hint::black_box;
use std::path::Path;

fn read_fixture(rel_path: &str) -> String {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join(rel_path);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn bench_antechamber_pipeline(c: &mut Criterion) {
    let mut group = c.benchmark_group("antechamber");

    let benzene = read_fixture("../../tests/antechamber_validation/amber_benzene/benzene.mol2");
    let aspirin = read_fixture("../tleap/tests/fixtures/gaff2_ligand/aspirin.mol2");

    let gasteiger_cfg = AntechamberConfig {
        net_charge: 0,
        charge_method: ChargeMethod::Gasteiger,
        optimize_geometry: false,
    };
    let am1bcc_sp_cfg = AntechamberConfig {
        net_charge: 0,
        charge_method: ChargeMethod::Am1Bcc,
        optimize_geometry: false,
    };
    let am1bcc_opt_cfg = AntechamberConfig {
        net_charge: 0,
        charge_method: ChargeMethod::Am1Bcc,
        optimize_geometry: true,
    };

    for (name, content) in [("benzene_12at", &benzene), ("aspirin_21at", &aspirin)] {
        group.bench_with_input(
            BenchmarkId::new("gasteiger", name),
            content,
            |b, content| {
                b.iter(|| parameterize_mol2(black_box(content), &gasteiger_cfg).unwrap());
            },
        );

        group.bench_with_input(
            BenchmarkId::new("am1bcc_sp", name),
            content,
            |b, content| {
                b.iter(|| parameterize_mol2(black_box(content), &am1bcc_sp_cfg).unwrap());
            },
        );
    }

    group.sample_size(10);
    for (name, content) in [("benzene_12at", &benzene), ("aspirin_21at", &aspirin)] {
        group.bench_with_input(
            BenchmarkId::new("am1bcc_opt", name),
            content,
            |b, content| {
                b.iter(|| parameterize_mol2(black_box(content), &am1bcc_opt_cfg).unwrap());
            },
        );
    }

    // parmchk2 empirical fallback
    let aspirin_typed = parameterize_mol2(&aspirin, &gasteiger_cfg).unwrap();
    let p2_cfg = Parmchk2Config::default();
    group.bench_with_input(
        BenchmarkId::new("parmchk2", "aspirin_21at"),
        &aspirin_typed.molecule,
        |b, mol| {
            b.iter(|| generate_frcmod(black_box(mol), &p2_cfg).unwrap());
        },
    );

    group.finish();
}

criterion_group!(benches, bench_antechamber_pipeline);
criterion_main!(benches);
