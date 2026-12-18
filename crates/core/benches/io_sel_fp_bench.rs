//! Criterion benchmarks for `rst-core` I/O parsers, VMD selection language, and interaction fingerprints.
//!
//! Run with: `cargo bench -p rst-core --bench io_sel_fp_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rst_core::amber::inpcrd::{parse_inpcrd, parse_inpcrd_str};
use rst_core::amber::prmtop::{parse_prmtop, parse_prmtop_str};
use rst_core::fingerprint::Session;
use rst_core::mmcif::parse_mmcif;
use rst_core::pdb::parse_pdb;
use rst_core::selection::{select, select_with_coordinates};
use rst_core::trajectory::dcd::{DcdReader, FrameRange};
use std::fmt::Write as _;
use std::hint::black_box;
use std::io::Write as _;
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

    // Synthetic mmCIF (2,000 atoms + unused loop categories)
    let mut mmcif_text = String::with_capacity(250_000);
    mmcif_text.push_str("data_bench\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n");
    for r in 1..=400 {
        let _ = writeln!(mmcif_text, "1 {r} ALA");
    }
    mmcif_text.push_str("loop_\n");
    for col in [
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
    ] {
        mmcif_text.push_str(col);
        mmcif_text.push('\n');
    }
    let atom_names = ["N", "CA", "C", "O", "CB"];
    let elems = ["N", "C", "C", "O", "C"];
    for idx in 0..2000usize {
        let res = idx / 5 + 1;
        let chain = if res <= 200 { "A" } else { "B" };
        let local_res = if res <= 200 { res } else { res - 200 };
        let ai = idx % 5;
        let _ = writeln!(
            mmcif_text,
            "ATOM {} {} {} . ALA {} {} {} {} {:.3} {:.3} {:.3} 1.00 85.00 1",
            idx + 1,
            elems[ai],
            atom_names[ai],
            chain,
            local_res,
            local_res,
            chain,
            (idx as f64) * 0.1,
            (idx as f64) * 0.2,
            (idx as f64) * 0.3
        );
    }
    group.throughput(Throughput::Bytes(mmcif_text.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("parse_mmcif", "synthetic_2000at"),
        &mmcif_text,
        |b, text| {
            b.iter(|| parse_mmcif(black_box(text)).unwrap());
        },
    );

    // Synthetic DCD (100 frames x 2,000 atoms with unit cell)
    let dir = tempfile::tempdir().unwrap();
    let dcd_path = dir.path().join("bench_100x2000.dcd");
    {
        let n_frames = 100usize;
        let n_atoms = 2000usize;
        let mut buf: Vec<u8> = Vec::with_capacity(n_frames * (56 + 3 * (8 + 4 * n_atoms)) + 256);
        let int = |b: &mut Vec<u8>, v: i32| b.extend_from_slice(&v.to_le_bytes());
        int(&mut buf, 84);
        buf.extend_from_slice(b"CORD");
        int(&mut buf, n_frames as i32);
        int(&mut buf, 0);
        int(&mut buf, 1);
        for _ in 0..6 {
            int(&mut buf, 0);
        }
        buf.extend_from_slice(&0.002f32.to_le_bytes());
        int(&mut buf, 1); // has_unit_cell
        buf.extend_from_slice(&[0u8; 32]);
        int(&mut buf, 24);
        int(&mut buf, 84);
        int(&mut buf, 84);
        int(&mut buf, 1);
        buf.extend_from_slice(&[b' '; 80]);
        int(&mut buf, 84);
        int(&mut buf, 4);
        int(&mut buf, n_atoms as i32);
        int(&mut buf, 4);
        for f in 0..n_frames {
            int(&mut buf, 48);
            for v in [50.0f64, 90.0, 50.0, 90.0, 90.0, 50.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            int(&mut buf, 48);
            for dim in 0..3 {
                int(&mut buf, 4 * n_atoms as i32);
                for a in 0..n_atoms {
                    let val = (f as f32) * 0.01 + (a as f32) * 0.001 + (dim as f32);
                    buf.extend_from_slice(&val.to_le_bytes());
                }
                int(&mut buf, 4 * n_atoms as i32);
            }
        }
        std::fs::File::create(&dcd_path)
            .and_then(|mut f| f.write_all(&buf))
            .unwrap();
        group.throughput(Throughput::Bytes(buf.len() as u64));
    }
    group.bench_function("dcd_stream_stride1_100x2000", |b| {
        b.iter(|| {
            let mut reader = DcdReader::open(black_box(&dcd_path)).unwrap();
            let mut count = 0usize;
            for frame in reader.frames(FrameRange::default()).unwrap() {
                count += frame.unwrap().positions.len();
            }
            black_box(count)
        });
    });
    group.bench_function("dcd_read_all_100x2000", |b| {
        b.iter(|| {
            let mut reader = DcdReader::open(black_box(&dcd_path)).unwrap();
            black_box(reader.read_all().unwrap())
        });
    });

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
