//! Criterion benchmarks for `rst-ipsae` (v1 ipSAE and directional ipSAE2).
//!
//! Run with: `cargo bench -p rst-ipsae --bench ipsae_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rst_ipsae::ipsae2::pae_reader::read_pae;
use rst_ipsae::ipsae2::structure_reader::read_atoms;
use rst_ipsae::{
    compute_ipsae2_from_arrays, compute_ipsae_from_arrays, Ipsae2ArrayOptions, Ipsae2Params,
    ScoringParams,
};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::io::Write as _;
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

struct SyntheticComplex {
    coords: Vec<[f64; 3]>,
    chains: Vec<String>,
    token_types: Vec<String>,
    plddt: Vec<f64>,
    pae: Vec<f64>,
}

fn build_two_chain_complex(n_total: usize) -> SyntheticComplex {
    let half = n_total / 2;
    let mut coords = Vec::with_capacity(n_total);
    let mut chains = Vec::with_capacity(n_total);
    let mut token_types = Vec::with_capacity(n_total);
    let mut plddt = Vec::with_capacity(n_total);

    for i in 0..n_total {
        let is_b = i >= half;
        let k = if is_b { i - half } else { i } as f64;
        let angle = k * 0.5;
        let r = 8.0 + 0.5 * (k * 0.2).sin();
        let x_offset = if is_b { 4.2 } else { 0.0 };
        coords.push([r * angle.cos() + x_offset, r * angle.sin(), k * 1.5]);
        chains.push(if is_b {
            "B".to_string()
        } else {
            "A".to_string()
        });
        token_types.push("protein".to_string());
        plddt.push(85.0 + 5.0 * (k * 0.1).sin());
    }

    let mut pae = vec![0.0; n_total * n_total];
    for i in 0..n_total {
        let row = i * n_total;
        for j in 0..n_total {
            let same_chain = (i < half) == (j < half);
            let dist = ((i as isize - j as isize).abs() as f64) * 0.05;
            pae[row + j] = if same_chain {
                (1.0 + dist).min(15.0)
            } else {
                // Interface residues have low PAE (< 10 A)
                let ci = i % half;
                let cj = j % half;
                let gap = (ci as isize - cj as isize).abs() as f64;
                (3.0 + 0.25 * gap).min(28.0)
            };
        }
    }

    SyntheticComplex {
        coords,
        chains,
        token_types,
        plddt,
        pae,
    }
}

fn bench_ipsae(c: &mut Criterion) {
    let mut group = c.benchmark_group("ipsae");
    group.sample_size(20);

    let mut chain_types = HashMap::new();
    chain_types.insert("A".to_string(), "protein".to_string());
    chain_types.insert("B".to_string(), "protein".to_string());
    let v1_params = ScoringParams::default();
    let v2_params = Ipsae2Params::default();
    let v2_legacy_params = Ipsae2Params {
        include_legacy_metrics: true,
        ..Ipsae2Params::default()
    };

    for n_tokens in [200, 500, 1000] {
        let data = build_two_chain_complex(n_tokens);
        group.throughput(Throughput::Elements((n_tokens * n_tokens) as u64));

        group.bench_with_input(BenchmarkId::new("v1_arrays", n_tokens), &data, |b, d| {
            b.iter(|| {
                compute_ipsae_from_arrays(
                    black_box(&d.coords),
                    black_box(&d.chains),
                    black_box(&chain_types),
                    black_box(&d.plddt),
                    black_box(&d.pae),
                    &v1_params,
                )
                .unwrap()
            });
        });

        let opts = Ipsae2ArrayOptions {
            plddt: Some(&data.plddt),
            ..Default::default()
        };
        group.bench_with_input(
            BenchmarkId::new("ipsae2_arrays", n_tokens),
            &data,
            |b, d| {
                b.iter(|| {
                    compute_ipsae2_from_arrays(
                        black_box(&d.coords),
                        black_box(&d.chains),
                        black_box(&d.token_types),
                        black_box(&d.pae),
                        &opts,
                        &v2_params,
                    )
                    .unwrap()
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("ipsae2_with_legacy", n_tokens),
            &data,
            |b, d| {
                b.iter(|| {
                    compute_ipsae2_from_arrays(
                        black_box(&d.coords),
                        black_box(&d.chains),
                        black_box(&d.token_types),
                        black_box(&d.pae),
                        &opts,
                        &v2_legacy_params,
                    )
                    .unwrap()
                });
            },
        );
    }

    group.finish();
}

fn make_npy_f64_2d(rows: usize, cols: usize, val: f64) -> Vec<u8> {
    let header_dict =
        format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let mut header = header_dict.into_bytes();
    let preamble = 10;
    let rem = (preamble + header.len() + 1) % 64;
    let pad = if rem == 0 { 0 } else { 64 - rem };
    header.resize(header.len() + pad, b' ');
    header.push(b'\n');

    let mut buf = Vec::with_capacity(preamble + header.len() + rows * cols * 8);
    buf.extend_from_slice(b"\x93NUMPY");
    buf.push(1);
    buf.push(0);
    buf.extend_from_slice(&(header.len() as u16).to_le_bytes());
    buf.extend_from_slice(&header);
    let bytes = val.to_le_bytes();
    for _ in 0..(rows * cols) {
        buf.extend_from_slice(&bytes);
    }
    buf
}

fn make_npy_f64_1d(len: usize, val: f64) -> Vec<u8> {
    let header_dict = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({len},), }}");
    let mut header = header_dict.into_bytes();
    let preamble = 10;
    let rem = (preamble + header.len() + 1) % 64;
    let pad = if rem == 0 { 0 } else { 64 - rem };
    header.resize(header.len() + pad, b' ');
    header.push(b'\n');

    let mut buf = Vec::with_capacity(preamble + header.len() + len * 8);
    buf.extend_from_slice(b"\x93NUMPY");
    buf.push(1);
    buf.push(0);
    buf.extend_from_slice(&(header.len() as u16).to_le_bytes());
    buf.extend_from_slice(&header);
    let bytes = val.to_le_bytes();
    for _ in 0..len {
        buf.extend_from_slice(&bytes);
    }
    buf
}

fn bench_ipsae_io(c: &mut Criterion) {
    let mut group = c.benchmark_group("ipsae_io");
    group.sample_size(20);

    let dir = tempfile::tempdir().unwrap();

    // 1. Synthetic AF3 JSON PAE (N=500)
    let n = 500usize;
    let json_path = dir.path().join("af3_pae_500.json");
    {
        let mut s = String::with_capacity(n * n * 6);
        s.push_str("{\"pae\":[");
        for i in 0..n {
            if i > 0 {
                s.push(',');
            }
            s.push('[');
            for j in 0..n {
                if j > 0 {
                    s.push(',');
                }
                let v = ((i as isize - j as isize).abs() as f64 * 0.05).min(25.0);
                let _ = write!(s, "{v:.2}");
            }
            s.push(']');
        }
        s.push_str("],\"plddt\":[");
        for i in 0..n {
            if i > 0 {
                s.push(',');
            }
            s.push_str("85.5");
        }
        s.push_str("],\"token_chain_ids\":[");
        for i in 0..n {
            if i > 0 {
                s.push(',');
            }
            s.push_str(if i < n / 2 { "\"A\"" } else { "\"B\"" });
        }
        s.push_str("],\"chain_pair_iptm\":[[0.9,0.75],[0.75,0.88]]}");
        std::fs::write(&json_path, &s).unwrap();
        group.throughput(Throughput::Bytes(s.len() as u64));
    }
    group.bench_function("read_pae_json_500", |b| {
        b.iter(|| read_pae(black_box(&json_path)).unwrap());
    });

    // 2. Synthetic NPZ PAE (N=500) with unused N x N arrays (pde, contact_probs)
    let npz_path = dir.path().join("boltz_pae_500.npz");
    {
        let file = std::fs::File::create(&npz_path).unwrap();
        let mut zip = ZipWriter::new(file);
        let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        zip.start_file("pae.npy", opts).unwrap();
        zip.write_all(&make_npy_f64_2d(n, n, 4.5)).unwrap();
        zip.start_file("pde.npy", opts).unwrap();
        zip.write_all(&make_npy_f64_2d(n, n, 2.0)).unwrap();
        zip.start_file("contact_probs.npy", opts).unwrap();
        zip.write_all(&make_npy_f64_2d(n, n, 0.5)).unwrap();
        zip.start_file("plddt.npy", opts).unwrap();
        zip.write_all(&make_npy_f64_1d(n, 85.0)).unwrap();
        zip.finish().unwrap();
        let size = std::fs::metadata(&npz_path).unwrap().len();
        group.throughput(Throughput::Bytes(size));
    }
    group.bench_function("read_pae_npz_500", |b| {
        b.iter(|| read_pae(black_box(&npz_path)).unwrap());
    });

    // 3. Synthetic mmCIF (2,000 atoms)
    let cif_path = dir.path().join("complex_2000.cif");
    {
        let mut s = String::with_capacity(200_000);
        s.push_str("data_bench\nloop_\n");
        for col in [
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_PDB_model_num",
        ] {
            s.push_str(col);
            s.push('\n');
        }
        let atom_names = ["N", "CA", "C", "O", "CB"];
        let elems = ["N", "C", "C", "O", "C"];
        for idx in 0..2000usize {
            let res = idx / 5 + 1;
            let chain = if res <= 200 { "A" } else { "B" };
            let local_res = if res <= 200 { res } else { res - 200 };
            let ai = idx % 5;
            let _ = writeln!(
                s,
                "ATOM {} {} {} . ALA {} {} {:.3} {:.3} {:.3} 85.00 1",
                idx + 1,
                elems[ai],
                atom_names[ai],
                chain,
                local_res,
                (idx as f64) * 0.1,
                (idx as f64) * 0.2,
                (idx as f64) * 0.3
            );
        }
        std::fs::write(&cif_path, &s).unwrap();
        group.throughput(Throughput::Bytes(s.len() as u64));
    }
    group.bench_function("read_atoms_mmcif_2000", |b| {
        b.iter(|| read_atoms(black_box(&cif_path)).unwrap());
    });

    group.finish();
}

criterion_group!(benches, bench_ipsae, bench_ipsae_io);
criterion_main!(benches);
