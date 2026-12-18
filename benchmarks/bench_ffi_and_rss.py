#!/usr/bin/env python3
"""Python-Rust FFI boundary overhead, GIL concurrency, and per-subsystem peak RSS baseline harness.

Usage:
    .venv/bin/python benchmarks/bench_ffi_and_rss.py
    .venv/bin/python benchmarks/bench_ffi_and_rss.py --json results_ffi_rss.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def format_time_ns(ns: float) -> str:
    if ns < 1_000:
        return f"{ns:.1f} ns"
    if ns < 1_000_000:
        return f"{ns / 1_000:.2f} us"
    if ns < 1_000_000_000:
        return f"{ns / 1_000_000:.2f} ms"
    return f"{ns / 1_000_000_000:.3f} s"


def time_callable(
    fn: Callable[[], Any], warmup: int = 3, repeats: int = 15
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    gc.collect()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - t0)
    return {
        "median_ns": statistics.median(samples),
        "mean_ns": statistics.mean(samples),
        "min_ns": min(samples),
        "std_ns": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "repeats": repeats,
    }


def generate_helix_coords(n_atoms: int) -> np.ndarray:
    t = np.arange(n_atoms, dtype=np.float64)
    angle = t * 0.4
    radius = 5.0 + 0.5 * np.sin(t * 0.1)
    return np.ascontiguousarray(
        np.column_stack([radius * np.cos(angle), radius * np.sin(angle), t * 1.52])
    )


def generate_trajectory(n_frames: int, n_atoms: int) -> np.ndarray:
    ref = generate_helix_coords(n_atoms)
    traj = np.empty((n_frames, n_atoms, 3), dtype=np.float64)
    i = np.arange(n_atoms, dtype=np.float64)
    for f in range(n_frames):
        off = 0.2 * np.sin(i + f * 0.1)
        traj[f, :, 0] = ref[:, 0] + off
        traj[f, :, 1] = ref[:, 1] + off * 0.5
        traj[f, :, 2] = ref[:, 2] + off * 0.3
    return traj


def run_ffi_benchmarks() -> dict[str, Any]:
    import rust_simulation_tools as rst

    results: dict[str, Any] = {}

    # 1. Kabsch align: C-contiguous vs non-contiguous (transpose/strided)
    for n_frames, n_atoms, reps in [(100, 1000, 15), (500, 5000, 5)]:
        traj_c = generate_trajectory(n_frames, n_atoms)
        ref_c = generate_helix_coords(n_atoms)
        idx = np.arange(0, n_atoms, 10, dtype=np.int64)
        traj_f = np.asfortranarray(traj_c)
        key = f"kabsch_align_{n_frames}f_{n_atoms}at"
        results[f"{key}_C"] = time_callable(
            lambda: rst.kabsch_align(traj_c, ref_c, idx), warmup=2, repeats=reps
        )
        results[f"{key}_F"] = time_callable(
            lambda: rst.kabsch_align(traj_f, ref_c, idx), warmup=2, repeats=reps
        )

    # 2. Unwrap system
    for n_frames, n_atoms, reps in [(100, 1000, 15), (500, 5000, 5)]:
        traj_c = generate_trajectory(n_frames, n_atoms) % 50.0
        box = np.full((n_frames, 3), 50.0, dtype=np.float64)
        results[f"unwrap_system_{n_frames}f_{n_atoms}at"] = time_callable(
            lambda: rst.unwrap_system(traj_c, box), warmup=2, repeats=reps
        )

    # 3. SASA single frame & trajectory
    coords_1000 = generate_helix_coords(1000)
    radii_1000 = np.full(1000, 1.7, dtype=np.float64)
    res_1000 = (np.arange(1000, dtype=np.int64) // 10)
    results["calculate_sasa_1000at_960pts"] = time_callable(
        lambda: rst.calculate_sasa(coords_1000, radii_1000, res_1000), warmup=2, repeats=10
    )
    traj_sasa = generate_trajectory(20, 1000)
    results["calculate_sasa_traj_20f_1000at"] = time_callable(
        lambda: rst.calculate_sasa_trajectory(traj_sasa, radii_1000, res_1000),
        warmup=1,
        repeats=5,
    )

    # 4. MM & GB energy on real protein-protein complex fixture
    pp_dir = REPO_ROOT / "crates/mmpbsa/tests/fixtures/complexes/protein_protein"
    top = rst.read_prmtop(str(pp_dir / "complex.prmtop"))
    coords_pp, _ = rst.read_inpcrd(str(pp_dir / "complex.inpcrd"))
    results[f"compute_mm_energy_{top.n_atoms}at"] = time_callable(
        lambda: rst.compute_mm_energy(top, coords_pp), warmup=3, repeats=20
    )
    results[f"compute_gb_energy_obc1_{top.n_atoms}at"] = time_callable(
        lambda: rst.compute_gb_energy(top, coords_pp), warmup=3, repeats=20
    )

    # 5. ipSAE2 from arrays (500 and 1000 tokens)
    for n_tok, reps in [(500, 10), (1000, 5)]:
        half = n_tok // 2
        coords = generate_helix_coords(n_tok)
        coords[half:, 0] += 4.2
        chains = ["A"] * half + ["B"] * (n_tok - half)
        tok_types = ["protein"] * n_tok
        pae = np.full((n_tok, n_tok), 4.0, dtype=np.float64)
        results[f"compute_ipsae2_arrays_{n_tok}tok"] = time_callable(
            lambda: rst.compute_ipsae2_from_arrays(coords, chains, tok_types, pae),
            warmup=2,
            repeats=reps,
        )

    # 6. GIL contention probe: 2 Python threads calling calculate_sasa concurrently vs 1 thread x 2
    def work_once():
        rst.calculate_sasa(coords_1000, radii_1000, res_1000)

    seq = time_callable(lambda: (work_once(), work_once()), warmup=1, repeats=5)

    def run_two_threads():
        t1 = threading.Thread(target=work_once)
        t2 = threading.Thread(target=work_once)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

    par = time_callable(run_two_threads, warmup=1, repeats=5)
    results["gil_probe_sasa_1000at_2x_sequential"] = seq
    results["gil_probe_sasa_1000at_2x_threads"] = par
    results["gil_probe_speedup_ratio"] = seq["median_ns"] / par["median_ns"]

    return results


# Subprocess worker snippets for isolated peak RSS measurements
RSS_WORKLOADS: dict[str, str] = {
    "baseline_import": """
import numpy as np
import rust_simulation_tools as rst
""",
    "prmtop_parse_1.4MB_membrane": """
import rust_simulation_tools as rst
top = rst.read_prmtop("crates/tleap/tests/fixtures/membrane_protein_solvated/reference.prmtop")
assert top.n_atoms > 0
""",
    "kabsch_align_500f_5000at": """
import numpy as np
import rust_simulation_tools as rst
traj = np.random.default_rng(0).standard_normal((500, 5000, 3))
ref = traj[0].copy()
idx = np.arange(0, 5000, 10, dtype=np.int64)
aligned = rst.kabsch_align(traj, ref, idx)
assert aligned.shape == traj.shape
""",
    "unwrap_system_500f_5000at": """
import numpy as np
import rust_simulation_tools as rst
traj = np.random.default_rng(0).uniform(0, 50, (500, 5000, 3))
box = np.full((500, 3), 50.0, dtype=np.float64)
unwrapped = rst.unwrap_system(traj, box)
assert unwrapped.shape == traj.shape
""",
    "sasa_traj_20f_1000at": """
import numpy as np
import rust_simulation_tools as rst
traj = np.random.default_rng(0).uniform(0, 30, (20, 1000, 3))
radii = np.full(1000, 1.7, dtype=np.float64)
res = np.arange(1000, dtype=np.int64) // 10
out = rst.calculate_sasa_trajectory(traj, radii, res)
assert len(out) > 0
""",
    "tleap_solvate_build_peptide": """
import rust_simulation_tools as rst
b = rst.SystemBuilder()
b.load_protein_ff19sb()
b.load_water_opc()
s = b.load_pdb("crates/tleap/tests/fixtures/ff19sb_peptide/peptide.pdb")
b.solvate_box(s, 10.0, 1.0)
b.add_ions(s, "Na+", 0)
top = b.parameterize(s, "peptide")
assert top.n_atoms > 0
""",
    "minimize_vacuum_50cyc_pp": """
import rust_simulation_tools as rst
top = rst.read_prmtop("crates/mmpbsa/tests/fixtures/complexes/protein_protein/complex.prmtop")
coords, _ = rst.read_inpcrd("crates/mmpbsa/tests/fixtures/complexes/protein_protein/complex.inpcrd")
cfg = rst.MinimizeConfig(max_cycles=50, sd_cycles=25, convergence_rms=1e-6)
res = rst.minimize_topology(top, coords, cfg)
assert res.cycles > 0
""",
    "mmpbsa_gb_single_frame_pp": """
import rust_simulation_tools as rst
top = rst.read_prmtop("crates/mmpbsa/tests/fixtures/complexes/protein_protein/complex.prmtop")
coords, _ = rst.read_inpcrd("crates/mmpbsa/tests/fixtures/complexes/protein_protein/complex.inpcrd")
res = rst.compute_binding_energy_single_frame(top, coords, list(range(7)), list(range(7, 13)))
assert res is not None
""",
    "antechamber_am1bcc_opt_aspirin": """
import tempfile, os
import rust_simulation_tools as rst
with tempfile.TemporaryDirectory() as td:
    out_mol2 = os.path.join(td, "aspirin_out.mol2")
    rst.parameterize_ligand("crates/tleap/tests/fixtures/gaff2_ligand/aspirin.mol2", out_mol2, net_charge=0, charge_method="am1bcc", optimize_geometry=True)
    assert os.path.exists(out_mol2)
""",
    "ipsae2_arrays_1000tok": """
import numpy as np
import rust_simulation_tools as rst
n = 1000
half = 500
coords = np.random.default_rng(0).uniform(0, 20, (n, 3))
chains = ["A"] * half + ["B"] * half
types = ["protein"] * n
pae = np.full((n, n), 4.0, dtype=np.float64)
out = rst.compute_ipsae2_from_arrays(coords, chains, types, pae)
assert len(out) > 0
""",
}


def run_rss_benchmarks() -> dict[str, Any]:
    results: dict[str, Any] = {}
    wrapper = """
import json, resource, sys, time
t0 = time.perf_counter_ns()
{code}
elapsed_ns = time.perf_counter_ns() - t0
ru = resource.getrusage(resource.RUSAGE_SELF)
# macOS reports ru_maxrss in bytes; Linux reports KiB
rss_bytes = ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024
print(json.dumps({{"elapsed_ns": elapsed_ns, "peak_rss_mib": rss_bytes / (1024 * 1024)}}))
"""
    for name, code in RSS_WORKLOADS.items():
        proc = subprocess.run(
            [sys.executable, "-c", wrapper.format(code=code)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            results[name] = {"error": proc.stderr.strip().splitlines()[-1] if proc.stderr else "failed"}
        else:
            last_line = proc.stdout.strip().splitlines()[-1]
            results[name] = json.loads(last_line)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="FFI boundary & peak RSS baseline benchmarks")
    parser.add_argument("--json", type=str, default=None, help="Export results to JSON")
    args = parser.parse_args()

    print("=== Python-Rust FFI Boundary Benchmarks ===")
    ffi = run_ffi_benchmarks()
    for k, v in ffi.items():
        if isinstance(v, dict) and "median_ns" in v:
            print(f"  {k:42s}  median={format_time_ns(v['median_ns']):>10s}  min={format_time_ns(v['min_ns']):>10s}")
        else:
            print(f"  {k:42s}  {v:.3f}x")

    print("\n=== Isolated Subprocess Peak RSS Benchmarks ===")
    rss = run_rss_benchmarks()
    for k, v in rss.items():
        if "error" in v:
            print(f"  {k:36s}  ERROR: {v['error']}")
        else:
            print(
                f"  {k:36s}  peak_rss={v['peak_rss_mib']:7.1f} MiB  wall={format_time_ns(v['elapsed_ns']):>10s}"
            )

    if args.json:
        out_path = Path(args.json)
        out_path.write_text(json.dumps({"ffi": ffi, "rss": rss}, indent=2))
        print(f"\nWrote JSON results to {out_path}")


if __name__ == "__main__":
    main()
