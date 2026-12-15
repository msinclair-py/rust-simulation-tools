//! Criterion benchmarks for `rst-core` I/O parsers, VMD selection language, and interaction fingerprints.
//!
//! Run with: `cargo bench -p rst-core --bench io_sel_fp_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rst_core::amber::inpcrd::{parse_inpcrd, parse_inpcrd_str};
use rst_core::amber::prmtop::{parse_prmtop, parse_prmtop_str};
use rst_core::fingerprint::Session;
use rst_core::pdb::parse_pdb;
use rst_core::selection::{select, select_with_coordinates};
use std::hint::black_box;
use std::path::Path;

fn fixture_path(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn bench_io_parsers(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_io");
    group.sample_size(20);

    for (name, rel) in [
        (
            "prmtop_all_residues_311KB",
            "../tleap/tests/fixtures/ff19sb_all_residues/reference.prmtop",
        ),
        (
            "prmtop_solvated_447KB",
            "../tleap/tests/fixtures/solvated_peptide/reference.prmtop",
        ),
        (
            "prmtop_membrane_1.4MB",
            "../tleap/tests/fixtures/membrane_protein_solvated/reference.prmtop",
        ),
    ] {
        let content = std::fs::read_to_string(fixture_path(rel)).unwrap();
        group.throughput(Throughput::Bytes(content.len() as u64));
        group.bench_with_input(
            BenchmarkId::new("parse_prmtop_str", name),
            &content,
            |b, text| {
                b.iter(|| parse_prmtop_str(black_box(text)).unwrap());
            },
        );
    }

    for (name, rel) in [
        ("pdb_1ubq_48KB", "../minimize/tests/fixtures/1ubq.pdb"),
        (
            "pdb_solvated_185KB",
            "../tleap/tests/fixtures/solvated_peptide/solvated.pdb",
        ),
        (
            "pdb_membrane_670KB",
            "../tleap/tests/fixtures/membrane_protein_solvated/system.pdb",
        ),
    ] {
        let content = std::fs::read_to_string(fixture_path(rel)).unwrap();
        group.throughput(Throughput::Bytes(content.len() as u64));
        group.bench_with_input(BenchmarkId::new("parse_pdb", name), &content, |b, text| {
            b.iter(|| parse_pdb(black_box(text)).unwrap());
        });
    }

    let inpcrd_text = std::fs::read_to_string(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.inpcrd",
    ))
    .unwrap();
    group.throughput(Throughput::Bytes(inpcrd_text.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("parse_inpcrd_str", "protein_protein_6KB"),
        &inpcrd_text,
        |b, text| {
            b.iter(|| parse_inpcrd_str(black_box(text)).unwrap());
        },
    );

    group.finish();
}

fn bench_selection(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_selection");

    let pp_top = parse_prmtop(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.prmtop",
    ))
    .unwrap();
    let pp_coords = parse_inpcrd(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.inpcrd",
    ))
    .unwrap()
    .positions;

    let mem_top = parse_prmtop(fixture_path(
        "../tleap/tests/fixtures/membrane_protein_solvated/reference.prmtop",
    ))
    .unwrap();
    let mem_pdb = parse_pdb(
        &std::fs::read_to_string(fixture_path(
            "../tleap/tests/fixtures/membrane_protein_solvated/system.pdb",
        ))
        .unwrap(),
    )
    .unwrap();
    let mem_coords: Vec<[f64; 3]> = mem_pdb.atoms.iter().map(|a| a.position).collect();

    for (label, expr) in [
        ("protein_and_ca", "protein and name CA"),
        ("resid_range_no_h", "resid 1-20 and not hydrogen"),
    ] {
        group.bench_with_input(
            BenchmarkId::new(format!("pp_{}at", pp_top.n_atoms()), label),
            expr,
            |b, expr| {
                b.iter(|| select(black_box(&pp_top), black_box(expr)).unwrap());
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("membrane_{}at", mem_top.n_atoms()), label),
            expr,
            |b, expr| {
                b.iter(|| select(black_box(&mem_top), black_box(expr)).unwrap());
            },
        );
    }

    group.bench_function(format!("within_5A_pp_{}at", pp_top.n_atoms()), |b| {
        b.iter(|| {
            select_with_coordinates(
                black_box(&pp_top),
                black_box("within 5.0 of resid 1-5"),
                black_box(&pp_coords),
            )
            .unwrap()
        });
    });

    if mem_coords.len() == mem_top.n_atoms() {
        group.sample_size(20);
        group.bench_function(format!("within_5A_membrane_{}at", mem_top.n_atoms()), |b| {
            b.iter(|| {
                select_with_coordinates(
                    black_box(&mem_top),
                    black_box("within 5.0 of protein"),
                    black_box(&mem_coords),
                )
                .unwrap()
            });
        });
    }

    group.finish();
}

fn bench_fingerprints(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_fingerprints");

    let pp_top = parse_prmtop(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.prmtop",
    ))
    .unwrap();
    let pp_coords = parse_inpcrd(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.inpcrd",
    ))
    .unwrap()
    .positions;
    let n_res = pp_top.n_residues();
    let n_atoms = pp_top.n_atoms();
    let half = n_res / 2;

    let mut session = Session::new(pp_top, None);
    session.set_target_residues((0..half).collect()).unwrap();
    session
        .set_binder_residues((half..n_res).collect())
        .unwrap();

    group.throughput(Throughput::Elements(n_atoms as u64));
    group.bench_function(format!("compute_frame_pp_{n_atoms}at"), |b| {
        b.iter(|| session.compute_frame(black_box(&pp_coords)).unwrap());
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_io_parsers,
    bench_selection,
    bench_fingerprints
);
criterion_main!(benches);
