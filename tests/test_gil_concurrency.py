"""Multithreaded GIL-release concurrency tests across rst-bindings entry points."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import rust_simulation_tools as rst


def _make_helix(n_atoms: int) -> np.ndarray:
    t = np.arange(n_atoms, dtype=np.float64)
    return np.ascontiguousarray(
        np.column_stack([5.0 * np.cos(t * 0.4), 5.0 * np.sin(t * 0.4), t * 1.52])
    )


def test_threadpool_sasa_kabsch_unwrap_ipsae_consistent():
    """Concurrent calls across SASA, Kabsch, unwrap, and ipSAE2 match serial baselines."""
    coords = _make_helix(80)
    radii = np.full(80, 1.7, dtype=np.float64)
    res_idx = np.arange(80, dtype=np.int64) // 4

    traj = np.stack([coords + i * 0.1 for i in range(10)])
    align_idx = np.arange(0, 80, 4, dtype=np.int64)
    boxes = np.full((10, 3), 50.0, dtype=np.float64)

    n_tok = 40
    ipsae_coords = _make_helix(n_tok)
    chains = ["A"] * 20 + ["B"] * 20
    types = ["prot"] * n_tok
    pae = np.full((n_tok, n_tok), 3.0, dtype=np.float64)

    expected_sasa = rst.calculate_total_sasa(coords, radii, n_sphere_points=200)
    expected_kabsch = rst.kabsch_align(traj, coords, align_idx)
    expected_unwrap = rst.unwrap_system(traj % 50.0, boxes)
    expected_ipsae = rst.compute_ipsae2_from_arrays(ipsae_coords, chains, types, pae)[0]["ipsae"]

    def worker(i: int) -> tuple[float, np.ndarray, np.ndarray, float]:
        s = rst.calculate_total_sasa(coords, radii, n_sphere_points=200)
        k = rst.kabsch_align(traj, coords, align_idx)
        u = rst.unwrap_system(traj % 50.0, boxes)
        ip = rst.compute_ipsae2_from_arrays(ipsae_coords, chains, types, pae)[0]["ipsae"]
        return s, k, u, ip

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(8)))

    for s, k, u, ip in results:
        assert s == pytest.approx(expected_sasa, abs=1e-12)
        np.testing.assert_allclose(k, expected_kabsch, atol=1e-12)
        np.testing.assert_allclose(u, expected_unwrap, atol=1e-12)
        assert ip == pytest.approx(expected_ipsae, abs=1e-12)


def test_threadpool_cached_mm_energy_and_gb_energy():
    """Concurrent compute_mm_energy (using OnceLock cache) and compute_gb_energy are race-free."""
    builder = rst.SystemBuilder()
    builder.load_protein_ff19sb()
    system = builder.load_pdb("crates/tleap/tests/fixtures/ff19sb_peptide/peptide.pdb")
    topo = builder.parameterize(system)
    coords = system.positions

    expected_mm = rst.compute_mm_energy(topo, coords).total()
    expected_gb = rst.compute_gb_energy(topo, coords).total

    # F-contiguous coords match C-contiguous
    coords_f = np.asfortranarray(coords)
    assert rst.compute_mm_energy(topo, coords_f).total() == pytest.approx(expected_mm, abs=1e-12)
    assert rst.compute_gb_energy(topo, coords_f).total == pytest.approx(expected_gb, abs=1e-12)

    # Invalid shape raises ValueError
    bad_coords = np.zeros((topo.n_atoms, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        rst.compute_mm_energy(topo, bad_coords)
    with pytest.raises(ValueError):
        rst.compute_gb_energy(topo, bad_coords)
    with pytest.raises(ValueError):
        rst.compute_sa_energy(topo, bad_coords)
    with pytest.raises(ValueError):
        rst.compute_pb_energy(topo, bad_coords)

    def worker(_: int) -> tuple[float, float]:
        mm = rst.compute_mm_energy(topo, coords).total()
        gb = rst.compute_gb_energy(topo, coords).total
        return mm, gb

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(8)))

    for mm, gb in results:
        assert mm == pytest.approx(expected_mm, abs=1e-12)
        assert gb == pytest.approx(expected_gb, abs=1e-12)
