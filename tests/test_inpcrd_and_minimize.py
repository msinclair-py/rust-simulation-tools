"""Tests for unified Inpcrd serialisation and in-memory minimization (#64)."""

from pathlib import Path

import numpy as np
import pytest

from rust_simulation_tools import (
    GbModel,
    GbParams,
    MinimizeConfig,
    compute_gb_energy,
    compute_mm_energy,
    minimize,
    minimize_topology,
    read_inpcrd,
    read_prmtop,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SOLUTE_DIR = REPO_ROOT / "crates" / "mmpbsa" / "tests" / "fixtures" / "solute"
SOLVATED_PEPTIDE_DIR = REPO_ROOT / "crates" / "tleap" / "tests" / "fixtures" / "solvated_peptide"


def _write_inpcrd(
    path: Path,
    coords: np.ndarray,
    box_dims: tuple[float, float, float] | None = None,
    box_angles: tuple[float, float, float] = (90.0, 90.0, 90.0),
    velocities: np.ndarray | None = None,
    title: str = "test inpcrd",
) -> None:
    header = f"{len(coords):6d}  0.1000000E+01" if velocities is not None else f"{len(coords):6d}"
    lines = [title, header]
    for block in ([coords] if velocities is None else [coords, velocities]):
        flat = np.asarray(block, dtype=np.float64).reshape(-1)
        for i in range(0, len(flat), 6):
            chunk = flat[i : i + 6]
            lines.append("".join(f"{v:12.7f}" for v in chunk))
    if box_dims is not None:
        bx, by, bz = box_dims
        a, b, g = box_angles
        lines.append(f"{bx:12.7f}{by:12.7f}{bz:12.7f}{a:12.7f}{b:12.7f}{g:12.7f}")
    path.write_text("\n".join(lines) + "\n")


def _load_solvated_peptide_coords_and_box() -> tuple[np.ndarray, tuple[float, float, float]]:
    pdb_lines = (SOLVATED_PEPTIDE_DIR / "solvated.pdb").read_text().splitlines()
    box_dims = None
    coords = []
    for line in pdb_lines:
        if line.startswith("CRYST1"):
            box_dims = (float(line[6:15]), float(line[15:24]), float(line[24:33]))
        elif line.startswith(("ATOM  ", "HETATM")):
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    assert box_dims is not None
    return np.asarray(coords, dtype=np.float64), box_dims


def test_read_inpcrd_skips_rst7_velocity_blocks(tmp_path: Path):
    coords = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float64)
    vels = np.array(
        [[-0.1, 0.2, -0.3], [0.4, -0.5, 0.6], [-0.7, 0.8, -0.9]],
        dtype=np.float64,
    )

    rst7_box = tmp_path / "with_vel_and_box.rst7"
    _write_inpcrd(rst7_box, coords, box_dims=(40.0, 45.0, 50.0), velocities=vels)
    pos, box = read_inpcrd(str(rst7_box))
    np.testing.assert_allclose(pos, coords, atol=1e-6)
    assert box is not None
    np.testing.assert_allclose(box, [40.0, 45.0, 50.0], atol=1e-6)

    rst7_nobox = tmp_path / "with_vel_no_box.rst7"
    _write_inpcrd(rst7_nobox, coords, box_dims=None, velocities=vels)
    pos2, box2 = read_inpcrd(str(rst7_nobox))
    np.testing.assert_allclose(pos2, coords, atol=1e-6)
    assert box2 is None


def test_minimize_accepts_topology_or_path_and_array_or_path_without_mutating_input(
    tmp_path: Path,
):
    prmtop_path = SOLUTE_DIR / "solute.prmtop"
    inpcrd_path = SOLUTE_DIR / "solute.inpcrd"
    topo = read_prmtop(str(prmtop_path))
    coords, _ = read_inpcrd(str(inpcrd_path))
    coords_snapshot = coords.copy()

    cfg = MinimizeConfig(max_cycles=3, sd_cycles=3)
    out_path = tmp_path / "minimized.inpcrd"

    # 1. AmberTopology + numpy array (in-memory, no disk round-trip)
    r_mem = minimize(topo, coords, config=cfg)
    assert r_mem.positions.shape == coords.shape
    assert r_mem.positions.dtype == np.float64
    # Caller input array must not be mutated
    np.testing.assert_array_equal(coords, coords_snapshot)
    assert not np.allclose(r_mem.positions, coords_snapshot)

    # 2. prmtop path + numpy array + output
    r_path_arr = minimize(str(prmtop_path), coords, config=cfg, output=str(out_path))
    np.testing.assert_allclose(r_path_arr.positions, r_mem.positions, atol=1e-12)
    assert r_path_arr.final_energy == pytest.approx(r_mem.final_energy, rel=1e-12)

    written_pos, _ = read_inpcrd(str(out_path))
    np.testing.assert_allclose(written_pos, r_mem.positions, atol=1e-6)

    # 3. AmberTopology + inpcrd path
    r_topo_file = minimize(topo, str(inpcrd_path), config=cfg)
    np.testing.assert_allclose(r_topo_file.positions, r_mem.positions, atol=1e-12)

    # 4. prmtop path + inpcrd path
    r_file_file = minimize(str(prmtop_path), str(inpcrd_path), config=cfg)
    np.testing.assert_allclose(r_file_file.positions, r_mem.positions, atol=1e-12)

    # 5. minimize_topology preserved as a thin alias accepting the same arguments
    r_alias = minimize_topology(topo, coords, config=cfg)
    np.testing.assert_allclose(r_alias.positions, r_mem.positions, atol=1e-12)
    assert r_alias.final_energy == pytest.approx(r_mem.final_energy, rel=1e-12)

    # Minimized positions match MM single-point energy
    mm_e = compute_mm_energy(topo, r_mem.positions)
    assert mm_e.total() == pytest.approx(r_mem.final_energy, rel=1e-5)


def test_minimize_box_dimensions_defaults_and_override(tmp_path: Path):
    prmtop_path = SOLVATED_PEPTIDE_DIR / "reference.prmtop"
    topo = read_prmtop(str(prmtop_path))
    coords, pdb_box = _load_solvated_peptide_coords_and_box()

    cfg = MinimizeConfig(max_cycles=2, sd_cycles=2, cutoff=7.0)

    # Array input with box_dimensions=None defaults from Topology box metadata (periodic PME)
    out_from_topo = tmp_path / "from_topo.inpcrd"
    res_topo_box = minimize(topo, coords, config=cfg, output=str(out_from_topo))
    assert res_topo_box.energy_components.elec_recip != 0.0
    _, written_box_topo = read_inpcrd(str(out_from_topo))
    assert written_box_topo is not None
    assert len(written_box_topo) == 3

    # Explicit box_dimensions=(lx, ly, lz) overrides the default
    override_box = (pdb_box[0] + 2.0, pdb_box[1] + 2.0, pdb_box[2] + 2.0)
    out_override = tmp_path / "override.inpcrd"
    res_override = minimize(
        topo,
        coords,
        config=cfg,
        output=str(out_override),
        box_dimensions=override_box,
    )
    assert res_override.energy_components.elec_recip != 0.0
    _, written_override = read_inpcrd(str(out_override))
    assert written_override is not None
    np.testing.assert_allclose(written_override, override_box, atol=1e-6)

    # File input with box_dimensions=None defaults from the Inpcrd box
    inpcrd_custom_box = tmp_path / "custom_box.inpcrd"
    file_box = (pdb_box[0] + 1.0, pdb_box[1] + 1.0, pdb_box[2] + 1.0)
    _write_inpcrd(inpcrd_custom_box, coords, box_dims=file_box)
    out_from_file = tmp_path / "from_file.inpcrd"
    minimize(topo, str(inpcrd_custom_box), config=cfg, output=str(out_from_file))
    _, written_from_file = read_inpcrd(str(out_from_file))
    assert written_from_file is not None
    np.testing.assert_allclose(written_from_file, file_box, atol=1e-6)


def test_minimize_rejects_non_orthorhombic_inpcrd_and_preserves_near_90_angles(tmp_path: Path):
    prmtop_path = SOLVATED_PEPTIDE_DIR / "reference.prmtop"
    topo = read_prmtop(str(prmtop_path))
    coords, pdb_box = _load_solvated_peptide_coords_and_box()
    cfg = MinimizeConfig(max_cycles=1, sd_cycles=1, cutoff=7.0)

    # Non-orthorhombic inpcrd fails fast with ValueError
    oct_inpcrd = tmp_path / "oct.inpcrd"
    _write_inpcrd(
        oct_inpcrd,
        coords,
        box_dims=pdb_box,
        box_angles=(90.0, 109.471219, 90.0),
    )
    with pytest.raises(ValueError, match="orthorhombic"):
        minimize(topo, str(oct_inpcrd), config=cfg)

    # Near-90° angles (|angle - 90| <= 1e-3) succeed and are preserved in output inpcrd
    near_angles = (90.0005, 89.9996, 90.0003)
    near_in = tmp_path / "near90.inpcrd"
    near_out = tmp_path / "near90_out.inpcrd"
    _write_inpcrd(near_in, coords, box_dims=pdb_box, box_angles=near_angles)
    minimize(topo, str(near_in), config=cfg, output=str(near_out))

    last_line = near_out.read_text().strip().splitlines()[-1]
    box_vals = [float(x) for x in last_line.split()]
    assert len(box_vals) == 6
    np.testing.assert_allclose(box_vals[3:], near_angles, atol=1e-6)


def test_minimize_validates_array_shape_and_box_dimensions():
    topo = read_prmtop(str(SOLUTE_DIR / "solute.prmtop"))
    with pytest.raises(ValueError):
        minimize(topo, np.zeros((topo.n_atoms, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        minimize(
            topo,
            np.zeros((topo.n_atoms, 3), dtype=np.float64),
            box_dimensions=(10.0, 10.0),
        )


def test_implicit_solvent_minimization_gbneck2_and_periodic_rejection():
    topo = read_prmtop(str(SOLUTE_DIR / "solute.prmtop"))
    coords, _ = read_inpcrd(str(SOLUTE_DIR / "solute.inpcrd"))

    gb = GbParams(model=GbModel.GbNeck2, salt_concentration=0.0)
    assert gb.model == GbModel.GbNeck2
    assert gb.offset == pytest.approx(0.195141)

    cfg = MinimizeConfig(max_cycles=10, sd_cycles=5, gb_params=gb)
    assert cfg.gb_params is not None
    assert cfg.gb_params.model == GbModel.GbNeck2

    # Periodic + GB must raise ValueError.
    with pytest.raises(ValueError, match="periodic"):
        minimize(
            topo,
            coords,
            config=cfg,
            box_dimensions=(50.0, 50.0, 50.0),
        )

    # Non-periodic implicit-solvent minimization runs and reports EGB.
    init_mm = compute_mm_energy(topo, coords).total()
    init_gb = compute_gb_energy(topo, coords, gb).total
    res = minimize(topo, coords, config=cfg)
    assert res.energy_components.gb < 0.0
    assert res.final_energy <= init_mm + init_gb + 1e-6
    recomputed_gb = compute_gb_energy(topo, res.positions, gb).total
    assert res.energy_components.gb == pytest.approx(recomputed_gb, rel=1e-9, abs=1e-9)
