//! Criterion benchmarks for `rst-ipsae` (v1 ipSAE and directional ipSAE2).
//!
//! Run with: `cargo bench -p rst-ipsae --bench ipsae_bench -- --noplot`

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rst_ipsae::{
    compute_ipsae2_from_arrays, compute_ipsae_from_arrays, Ipsae2ArrayOptions, Ipsae2Params,
    ScoringParams,
};
use std::collections::HashMap;
use std::hint::black_box;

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

criterion_group!(benches, bench_ipsae);
criterion_main!(benches);
