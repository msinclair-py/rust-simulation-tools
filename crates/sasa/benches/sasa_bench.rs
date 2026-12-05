use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rst_sasa::{generate_fibonacci_sphere, SasaConfig, SasaModel};
use std::hint::black_box;

fn generate_helix_coords(n_atoms: usize) -> Vec<[f64; 3]> {
    (0..n_atoms)
        .map(|i| {
            let t = i as f64;
            let angle = t * 0.4;
            let radius = 5.0 + 0.5 * (t * 0.1).sin();
            [radius * angle.cos(), radius * angle.sin(), t * 1.52]
        })
        .collect()
}

fn generate_radii(n_atoms: usize) -> Vec<f64> {
    (0..n_atoms)
        .map(|i| match i % 4 {
            0 => 1.70,
            1 => 1.55,
            2 => 1.52,
            _ => 1.20,
        })
        .collect()
}

fn generate_residue_indices(n_atoms: usize, atoms_per_residue: usize) -> Vec<usize> {
    (0..n_atoms).map(|i| i / atoms_per_residue).collect()
}

fn bench_sasa(c: &mut Criterion) {
    let mut group = c.benchmark_group("sasa");

    for n_points in [92, 162, 642, 960, 2000] {
        group.bench_with_input(
            BenchmarkId::new("fibonacci_sphere", n_points),
            &n_points,
            |b, &n| {
                b.iter(|| generate_fibonacci_sphere(black_box(n)));
            },
        );
    }

    for n_atoms in [100, 300, 1000, 3000] {
        let radii = generate_radii(n_atoms);
        let residue_indices = generate_residue_indices(n_atoms, 10);

        group.bench_with_input(
            BenchmarkId::new("model_construction", n_atoms),
            &(&radii, &residue_indices),
            |b, &(radii, res_idx)| {
                b.iter(|| {
                    SasaModel::new(black_box(radii), black_box(res_idx), SasaConfig::default())
                });
            },
        );
    }

    for n_atoms in [100, 300, 1000] {
        let coords = generate_helix_coords(n_atoms);
        let radii = generate_radii(n_atoms);
        let residue_indices = generate_residue_indices(n_atoms, 10);
        let model = SasaModel::new(&radii, &residue_indices, SasaConfig::default());

        group.throughput(Throughput::Elements(n_atoms as u64));

        group.bench_with_input(
            BenchmarkId::new("per_atom_sasa", n_atoms),
            &(&model, &coords),
            |b, &(model, coords)| {
                b.iter(|| model.per_atom(black_box(coords)));
            },
        );

        group.bench_with_input(
            BenchmarkId::new("per_residue_sasa", n_atoms),
            &(&model, &coords),
            |b, &(model, coords)| {
                b.iter(|| model.per_residue(black_box(coords)));
            },
        );
    }

    {
        let n_atoms = 300;
        let coords = generate_helix_coords(n_atoms);
        let radii = generate_radii(n_atoms);
        let residue_indices = generate_residue_indices(n_atoms, 10);

        for n_points in [92, 162, 642, 960] {
            let model = SasaModel::new(
                &radii,
                &residue_indices,
                SasaConfig {
                    probe_radius: 1.4,
                    n_sphere_points: n_points,
                },
            );
            let label = format!("{}pts", n_points);

            group.bench_with_input(
                BenchmarkId::new("varying_precision", &label),
                &(&model, &coords),
                |b, &(model, coords)| {
                    b.iter(|| model.per_atom(black_box(coords)));
                },
            );
        }
    }

    group.finish();
}

fn bench_sasa_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("scaling");
    group.sample_size(20);

    for n_atoms in [100, 200, 400, 800, 1600] {
        let coords = generate_helix_coords(n_atoms);
        let radii = generate_radii(n_atoms);
        let residue_indices = generate_residue_indices(n_atoms, 10);
        let model = SasaModel::new(&radii, &residue_indices, SasaConfig::default());

        group.throughput(Throughput::Elements(n_atoms as u64));

        group.bench_with_input(
            BenchmarkId::new("sasa_scaling", n_atoms),
            &(&model, &coords),
            |b, &(model, coords)| {
                b.iter(|| model.per_atom(black_box(coords)));
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_sasa, bench_sasa_scaling);
criterion_main!(benches);
