//! Criterion benchmarks for `rst-minimize` (vacuum, GB implicit solvent, and PBC+PME minimization).
//!
//! Run with: `cargo bench -p rst-minimize --bench minimize_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_minimize::{minimize, MinimizeConfig};
use rst_mm::gb::{GbModel, GbParams};
use std::hint::black_box;
use std::path::Path;

fn fixture_path(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn bench_minimize(c: &mut Criterion) {
    let mut group = c.benchmark_group("minimize");
    group.sample_size(10);

    // Real protein-protein complex fixture (vacuum & GB implicit solvent)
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

    let vacuum_cfg = MinimizeConfig {
        max_cycles: 50,
        sd_cycles: 25,
        convergence_rms: 1e-6, // force full 50 cycles
        ..MinimizeConfig::default()
    };
    group.bench_with_input(
        BenchmarkId::new("vacuum_50cyc", format!("{n_atoms}at")),
        &(&top, &coords, &vacuum_cfg),
        |b, &(top, coords, cfg)| {
            b.iter(|| minimize(black_box(top), black_box(coords), None, cfg).unwrap());
        },
    );

    for (label, gb_model) in [
        ("igb2_obc1", GbModel::ObcI),
        ("igb8_neck2", GbModel::GbNeck2),
    ] {
        let gb_cfg = MinimizeConfig {
            max_cycles: 20,
            sd_cycles: 10,
            convergence_rms: 1e-6,
            gb_params: Some(GbParams::for_model(gb_model)),
            ..MinimizeConfig::default()
        };
        group.bench_with_input(
            BenchmarkId::new(format!("{label}_20cyc"), format!("{n_atoms}at")),
            &(&top, &coords, &gb_cfg),
            |b, &(top, coords, cfg)| {
                b.iter(|| minimize(black_box(top), black_box(coords), None, cfg).unwrap());
            },
        );
    }

    // Periodic PBC + PME minimization on solvated peptide
    let solv_top = parse_prmtop(fixture_path(
        "../tleap/tests/fixtures/solvated_peptide/reference.prmtop",
    ))
    .unwrap();
    let solv_pdb = rst_core::pdb::parse_pdb_file(&fixture_path(
        "../tleap/tests/fixtures/solvated_peptide/solvated.pdb",
    ))
    .unwrap();
    let solv_coords: Vec<[f64; 3]> = solv_pdb.atoms.iter().map(|a| a.position).collect();
    if solv_coords.len() == solv_top.n_atoms() {
        // Compute bounding box + small margin for orthorhombic PBC
        let (mut min_c, mut max_c) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &solv_coords {
            for k in 0..3 {
                min_c[k] = min_c[k].min(p[k]);
                max_c[k] = max_c[k].max(p[k]);
            }
        }
        let box_dims = [
            (max_c[0] - min_c[0]).max(22.0) + 2.0,
            (max_c[1] - min_c[1]).max(22.0) + 2.0,
            (max_c[2] - min_c[2]).max(22.0) + 2.0,
        ];
        let pme_cfg = MinimizeConfig {
            max_cycles: 10,
            sd_cycles: 5,
            convergence_rms: 1e-6,
            cutoff: 8.0,
            ..MinimizeConfig::default()
        };
        let n_solv = solv_top.n_atoms();
        group.bench_with_input(
            BenchmarkId::new("pbc_pme_10cyc", format!("{n_solv}at")),
            &(&solv_top, &solv_coords, box_dims, &pme_cfg),
            |b, &(top, coords, box_dims, cfg)| {
                b.iter(|| {
                    minimize(black_box(top), black_box(coords), Some(box_dims), cfg).unwrap()
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_minimize);
criterion_main!(benches);
