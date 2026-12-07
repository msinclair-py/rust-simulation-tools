"""Python binding seam tests for consolidated trajectory streaming and Fragment unwrapping (#61)."""

from pathlib import Path
import struct

import numpy as np
import pytest

from rust_simulation_tools import (
    AmberTopology,
    DcdReader,
    MdcrdReader,
    compute_binding_energy,
    compute_binding_energy_single_frame,
    read_prmtop,
    unwrap_dcd,
    unwrap_system,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def write_dcd(
    path: Path,
    frames: list[np.ndarray],
    boxes: list[tuple[float, float, float]] | None = None,
) -> Path:
    n_atoms = len(frames[0]) if frames else 0
    buf = bytearray()
    buf += struct.pack("<i", 84)
    buf += b"CORD"
    buf += struct.pack("<i", len(frames))
    buf += struct.pack("<i", 0)
    buf += struct.pack("<i", 1)
    buf += struct.pack("<6i", 0, 0, 0, 0, 0, 0)
    buf += struct.pack("<f", 0.002)
    buf += struct.pack("<i", 1 if boxes is not None else 0)
    buf += b"\x00" * 32
    buf += struct.pack("<i", 24)
    buf += struct.pack("<i", 84)

    buf += struct.pack("<i", 84)
    buf += struct.pack("<i", 1)
    buf += b" " * 80
    buf += struct.pack("<i", 84)

    buf += struct.pack("<i", 4)
    buf += struct.pack("<i", n_atoms)
    buf += struct.pack("<i", 4)

    for idx, frame in enumerate(frames):
        coords = np.asarray(frame, dtype=np.float32)
        if boxes is not None:
            a, b, c = boxes[idx]
            buf += struct.pack("<i", 48)
            buf += struct.pack("<6d", a, 90.0, b, 90.0, 90.0, c)
            buf += struct.pack("<i", 48)
        for dim in range(3):
            buf += struct.pack("<i", 4 * n_atoms)
            buf += coords[:, dim].tobytes()
            buf += struct.pack("<i", 4 * n_atoms)

    path.write_bytes(bytes(buf))
    return path


def write_mdcrd(
    path: Path,
    frames: list[np.ndarray],
    boxes: list[tuple[float, float, float]] | None = None,
) -> Path:
    lines = ["test mdcrd\n"]
    for idx, frame in enumerate(frames):
        flat = np.asarray(frame, dtype=np.float64).reshape(-1)
        for start in range(0, len(flat), 10):
            chunk = flat[start : start + 10]
            lines.append("".join(f"{v:8.3f}" for v in chunk) + "\n")
        if boxes is not None:
            a, b, c = boxes[idx]
            lines.append(f"{a:8.3f}{b:8.3f}{c:8.3f}\n")
    path.write_text("".join(lines))
    return path


def test_dcd_read_all_validates_empty_and_packs_unit_cells(tmp_path: Path):
    empty_dcd = write_dcd(tmp_path / "empty.dcd", [], None)
    with pytest.raises(ValueError, match="No frames"):
        DcdReader(str(empty_dcd)).read_all()

    frames = [np.array([[1.0, 2.0, 3.0]]), np.array([[4.0, 5.0, 6.0]])]
    boxes = [(30.0, 31.0, 32.0), (33.0, 34.0, 35.0)]
    boxed_dcd = write_dcd(tmp_path / "boxed.dcd", frames, boxes)
    traj, cells = DcdReader(str(boxed_dcd)).read_all()
    assert traj.shape == (2, 1, 3)
    assert cells is not None and cells.shape == (2, 6)
    np.testing.assert_allclose(cells[:, :3], boxes, atol=1e-5)

    unboxed_dcd = write_dcd(tmp_path / "unboxed.dcd", frames, None)
    traj2, cells2 = DcdReader(str(unboxed_dcd)).read_all()
    assert traj2.shape == (2, 1, 3)
    assert cells2 is None


def test_mdcrd_reader_preserves_read_frame_and_exposes_read_frame_with_box(tmp_path: Path):
    frames = [
        np.array([[1.25, 2.5, 3.75], [4.0, 5.125, 6.25]]),
        np.array([[7.5, 8.0, 9.5], [10.0, 11.25, 12.5]]),
    ]
    boxes = [(30.0, 31.5, 32.0), (30.5, 32.0, 32.5)]
    mdcrd_boxed = write_mdcrd(tmp_path / "boxed.mdcrd", frames, boxes)
    mdcrd_unboxed = write_mdcrd(tmp_path / "unboxed.mdcrd", frames, None)

    # read_frame() and iteration preserve (n_atoms, 3) coordinate arrays
    reader = MdcrdReader(str(mdcrd_boxed), n_atoms=2, has_box=True)
    f0 = reader.read_frame()
    assert isinstance(f0, np.ndarray) and f0.shape == (2, 3)
    np.testing.assert_allclose(f0, frames[0], atol=1e-3)
    iter_frames = list(MdcrdReader(str(mdcrd_boxed), n_atoms=2, has_box=True))
    assert len(iter_frames) == 2
    assert all(f.shape == (2, 3) for f in iter_frames)

    # read_frame_with_box() returns (coords, box_lengths) in Å
    reader_box = MdcrdReader(str(mdcrd_boxed), n_atoms=2, has_box=True)
    res0 = reader_box.read_frame_with_box()
    assert res0 is not None
    c0, b0 = res0
    assert c0.shape == (2, 3)
    np.testing.assert_allclose(c0, frames[0], atol=1e-3)
    np.testing.assert_allclose(b0, boxes[0], atol=1e-3)

    res1 = reader_box.read_frame_with_box()
    assert res1 is not None
    c1, b1 = res1
    np.testing.assert_allclose(c1, frames[1], atol=1e-3)
    np.testing.assert_allclose(b1, boxes[1], atol=1e-3)
    assert reader_box.read_frame_with_box() is None

    # When has_box=False, box_lengths is None
    reader_nobox = MdcrdReader(str(mdcrd_unboxed), n_atoms=2, has_box=False)
    c_nb, b_nb = reader_nobox.read_frame_with_box()
    assert c_nb.shape == (2, 3)
    assert b_nb is None


def test_unwrap_dcd_accepts_fragment_indices_and_topology(tmp_path: Path):
    frames = [
        np.array([[9.6, 5.0, 5.0], [0.4, 5.0, 5.0], [2.0, 5.0, 5.0]], dtype=np.float64),
        np.array([[0.2, 5.0, 5.0], [1.0, 5.0, 5.0], [2.3, 5.0, 5.0]], dtype=np.float64),
    ]
    boxes = [(10.0, 10.0, 10.0), (10.0, 10.0, 10.0)]
    dcd_path = write_dcd(tmp_path / "broken_frag.dcd", frames, boxes)

    raw_traj, raw_cells = DcdReader(str(dcd_path)).read_all()
    frags = [0, 0, 1]
    expected = unwrap_system(raw_traj, raw_cells[:, :3], fragment_indices=frags)

    got, got_boxes = unwrap_dcd(str(dcd_path), fragment_indices=frags)
    np.testing.assert_allclose(got, expected, atol=1e-5)
    np.testing.assert_allclose(got_boxes, boxes, atol=1e-5)
    assert abs(got[0, 1, 0] - 10.4) < 1e-4
    assert abs(got[1, 1, 0] - 11.0) < 1e-4

    # Also test topology argument on the real amber.prmtop / synthetic broken DCD
    prmtop_path = DATA_DIR / "amber.prmtop"
    if prmtop_path.exists():
        topo = read_prmtop(str(prmtop_path))
        n = topo.n_atoms
        # Build a 2-frame DCD with n atoms where bonded atoms 0 and 1 straddle x=50 Å
        f0 = np.full((n, 3), 25.0, dtype=np.float64)
        f1 = np.full((n, 3), 25.5, dtype=np.float64)
        f0[0, 0] = 49.5
        f0[1, 0] = 0.5
        f1[0, 0] = 0.2
        f1[1, 0] = 1.2
        topo_dcd = write_dcd(
            tmp_path / "topo_frag.dcd",
            [f0, f1],
            [(50.0, 50.0, 50.0), (50.0, 50.0, 50.0)],
        )
        raw_t, raw_c = DcdReader(str(topo_dcd)).read_all()
        exp_topo = unwrap_system(raw_t, raw_c[:, :3], topology=topo)
        got_topo, _ = unwrap_dcd(str(topo_dcd), topology=topo)
        np.testing.assert_allclose(got_topo, exp_topo, atol=1e-5)


def test_mmpbsa_trajectory_format_dispatch_and_validation(tmp_path: Path):
    prmtop_path = DATA_DIR / "amber.prmtop"
    dcd_src = DATA_DIR / "amber.dcd"
    if not prmtop_path.exists() or not dcd_src.exists():
        pytest.skip("amber test fixtures not available")

    topo = read_prmtop(str(prmtop_path))
    reader = DcdReader(str(dcd_src))
    frames = []
    for _ in range(3):
        f = reader.read_frame()
        assert f is not None
        frames.append(f[0])

    dcd_upper = write_dcd(tmp_path / "TRAJ.DCD", frames, None)
    mdcrd_num = write_mdcrd(tmp_path / "_MMPBSA_complex.mdcrd.0", frames, None)

    ref = compute_binding_energy_single_frame(
        topo,
        frames[1],
        receptor_residues=[0],
        ligand_residues=[1],
        allow_covalent_cuts=True,
    )

    # Omitted format auto-dispatches .DCD and numbered .mdcrd.0 with identical frame subsets
    res_dcd = compute_binding_energy(
        topo,
        str(dcd_upper),
        receptor_residues=[0],
        ligand_residues=[1],
        start_frame=1,
        end_frame=3,
        stride=2,
        allow_covalent_cuts=True,
    )
    res_mdcrd = compute_binding_energy(
        topo,
        str(mdcrd_num),
        receptor_residues=[0],
        ligand_residues=[1],
        start_frame=1,
        end_frame=3,
        stride=2,
        allow_covalent_cuts=True,
    )
    assert len(res_dcd.frames) == 1
    assert len(res_mdcrd.frames) == 1
    assert abs(res_dcd.mean_delta_total - ref.delta_total) < 1e-2
    assert abs(res_mdcrd.mean_delta_total - ref.delta_total) < 1e-2

    # Case-insensitive explicit format names
    res_explicit = compute_binding_energy(
        topo,
        str(dcd_upper),
        receptor_residues=[0],
        ligand_residues=[1],
        trajectory_format="DCD",
        start_frame=1,
        end_frame=2,
        allow_covalent_cuts=True,
    )
    assert len(res_explicit.frames) == 1

    # Unknown explicit formats raise ValueError
    for bad_fmt in ("xtc", "nc"):
        with pytest.raises(ValueError, match="Unsupported trajectory format"):
            compute_binding_energy(
                topo,
                str(dcd_upper),
                receptor_residues=[0],
                ligand_residues=[1],
                trajectory_format=bad_fmt,
                allow_covalent_cuts=True,
            )
