"""End-to-end unit convention tests across the Python API (ADR-0002: Å, Å², kcal/mol, e)."""

import struct
from pathlib import Path

import numpy as np
import pytest

from rust_simulation_tools import (
    DcdReader,
    FingerprintSession,
    GbParams,
    MdcrdReader,
    MinimizeConfig,
    PbParams,
    SaParams,
    SystemBuilder,
    calculate_sasa,
    compute_am1_charges,
    compute_binding_energy,
    compute_binding_energy_single_frame,
    compute_fingerprints,
    compute_gb_energy,
    compute_ipsae,
    compute_ipsae_from_arrays,
    compute_mm_energy,
    compute_pb_energy,
    compute_sa_energy,
    compute_sasa_from_topology,
    compute_sasa_trajectory_from_topology,
    decompose_binding_energy,
    get_radii_array,
    kabsch_align,
    minimize,
    quasi_harmonic_entropy,
    read_inpcrd,
    read_prmtop,
    unwrap_dcd,
    unwrap_system,
)


def write_dcd(
    path: Path,
    frames: list[np.ndarray],
    boxes: list[tuple[float, float, float]] | None = None,
) -> Path:
    """Write a little-endian CHARMM-style DCD file with coordinates and boxes in Å."""
    n_frames = len(frames)
    n_atoms = frames[0].shape[0] if n_frames > 0 else 0
    buf = bytearray()

    def pack_i32(val: int) -> None:
        buf.extend(struct.pack("<i", val))

    # Block 1: 84-byte header
    pack_i32(84)
    buf.extend(b"CORD")
    pack_i32(n_frames)
    pack_i32(0)  # start timestep
    pack_i32(1)  # interval
    for _ in range(6):
        pack_i32(0)
    buf.extend(struct.pack("<f", 0.002))
    pack_i32(1 if boxes is not None else 0)
    buf.extend(b"\x00" * 32)
    pack_i32(24)  # CHARMM version
    pack_i32(84)

    # Block 2: title
    pack_i32(84)
    pack_i32(1)
    buf.extend(b" " * 80)
    pack_i32(84)

    # Block 3: atom count
    pack_i32(4)
    pack_i32(n_atoms)
    pack_i32(4)

    for idx, frame in enumerate(frames):
        if boxes is not None:
            a, b, c = boxes[idx]
            pack_i32(48)
            # On-disk CHARMM order: a, gamma, b, beta, alpha, c
            buf.extend(struct.pack("<6d", a, 90.0, b, 90.0, 90.0, c))
            pack_i32(48)
        for dim in range(3):
            pack_i32(4 * n_atoms)
            buf.extend(np.asarray(frame[:, dim], dtype="<f4").tobytes())
            pack_i32(4 * n_atoms)

    path.write_bytes(bytes(buf))
    return path


def write_inpcrd(
    path: Path,
    coords: np.ndarray,
    box: tuple[float, float, float] | None = None,
) -> Path:
    """Write an AMBER ASCII inpcrd file with coordinates and optional orthorhombic box in Å."""
    flat = [f"{v:12.7f}" for v in coords.reshape(-1)]
    coord_lines = ["".join(flat[i : i + 6]) for i in range(0, len(flat), 6)]
    lines = ["unit_test", f"{len(coords):6d}", *coord_lines]
    if box is not None:
        a, b, c = box
        lines.append(f"{a:12.7f}{b:12.7f}{c:12.7f}{90.0:12.7f}{90.0:12.7f}{90.0:12.7f}")
    path.write_text("\n".join(lines) + "\n")
    return path


def write_mdcrd(
    path: Path,
    frames: list[np.ndarray],
    boxes: list[tuple[float, float, float]] | None = None,
) -> Path:
    """Write an AMBER ASCII mdcrd trajectory with coordinates and optional boxes in Å."""
    lines = ["unit_test_mdcrd"]
    for idx, frame in enumerate(frames):
        vals = [f"{v:8.3f}" for v in frame.reshape(-1)]
        lines.extend("".join(vals[i : i + 10]) for i in range(0, len(vals), 10))
        if boxes is not None:
            a, b, c = boxes[idx]
            lines.append(f"{a:8.3f}{b:8.3f}{c:8.3f}")
    path.write_text("\n".join(lines) + "\n")
    return path


class TestReaderUnitsSeam:
    """Seam 1: All coordinate and trajectory readers return Å and degrees."""

    def test_inpcrd_dcd_mdcrd_and_unwrap_dcd_agree_in_angstroms(self, tmp_path: Path):
        expected_coords = np.array(
            [[1.0, 2.0, 3.0], [4.5, 5.5, 6.5]],
            dtype=np.float64,
        )
        expected_box = (50.0, 60.0, 70.0)

        inpcrd_path = write_inpcrd(tmp_path / "sys.inpcrd", expected_coords, expected_box)
        dcd_path = write_dcd(tmp_path / "sys.dcd", [expected_coords], [expected_box])
        mdcrd_path = write_mdcrd(tmp_path / "sys.mdcrd", [expected_coords], [expected_box])

        inpcrd_pos, inpcrd_box = read_inpcrd(str(inpcrd_path))
        np.testing.assert_allclose(inpcrd_pos, expected_coords, atol=1e-6)
        np.testing.assert_allclose(inpcrd_box, expected_box, atol=1e-6)

        dcd = DcdReader(str(dcd_path))
        dcd_frame, dcd_cell = dcd.read_frame()
        np.testing.assert_allclose(dcd_frame, expected_coords, atol=1e-5)
        np.testing.assert_allclose(dcd_cell, [50.0, 60.0, 70.0, 90.0, 90.0, 90.0], atol=1e-5)

        dcd_at, dcd_at_cell = dcd.read_frame_at(0)
        np.testing.assert_allclose(dcd_at, expected_coords, atol=1e-5)
        np.testing.assert_allclose(dcd_at_cell, [50.0, 60.0, 70.0, 90.0, 90.0, 90.0], atol=1e-5)

        dcd_all, dcd_boxes = DcdReader(str(dcd_path)).read_all()
        np.testing.assert_allclose(dcd_all[0], expected_coords, atol=1e-5)
        np.testing.assert_allclose(dcd_boxes[0], [50.0, 60.0, 70.0, 90.0, 90.0, 90.0], atol=1e-5)

        mdcrd_frame = next(MdcrdReader(str(mdcrd_path), n_atoms=2, has_box=True))
        np.testing.assert_allclose(mdcrd_frame, expected_coords, atol=1e-3)

    def test_unwrap_dcd_returns_angstroms_matching_unwrap_system(self, tmp_path: Path):
        frame0 = np.array([[9.0, 5.0, 5.0]], dtype=np.float64)
        frame1_wrapped = np.array([[0.5, 5.0, 5.0]], dtype=np.float64)
        dcd_path = write_dcd(
            tmp_path / "pbc.dcd",
            [frame0, frame1_wrapped],
            [(10.0, 10.0, 10.0), (10.0, 10.0, 10.0)],
        )

        unwrapped, boxes = unwrap_dcd(str(dcd_path))
        np.testing.assert_allclose(boxes, [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]], atol=1e-5)
        np.testing.assert_allclose(
            unwrapped,
            [[[9.0, 5.0, 5.0]], [[10.5, 5.0, 5.0]]],
            atol=1e-5,
        )

        raw_traj, raw_cells = DcdReader(str(dcd_path)).read_all()
        via_unwrap_system = unwrap_system(raw_traj, raw_cells[:, :3])
        np.testing.assert_allclose(unwrapped, via_unwrap_system, atol=1e-5)


def write_two_ion_prmtop(path: Path) -> Path:
    """Write a 2-atom, 2-residue prmtop (+1e receptor, -1e ligand, LJ σ=3.0 Å, ε=0.2 kcal/mol)."""
    pointers = [0] * 28
    pointers[0] = 2   # NATOM
    pointers[1] = 1   # NTYPES
    pointers[10] = 2  # NEXT (each atom has 1 entry in EXCLUDED_ATOMS_LIST: 0 = none)
    pointers[11] = 2  # NRES
    pointers_str = "".join(f"{x:8d}" for x in pointers[:10]) + "\n"
    pointers_str += "".join(f"{x:8d}" for x in pointers[10:20]) + "\n"
    pointers_str += "".join(f"{x:8d}" for x in pointers[20:])

    # AMBER charge units: q_amber = q_e * 18.2223
    q_amber = 18.2223
    # LJ: sigma = 3.0 Å, epsilon = 0.2 kcal/mol -> A = 4*eps*sigma^12, B = 4*eps*sigma^6
    acoef = 4.0 * 0.2 * (3.0**12)
    bcoef = 4.0 * 0.2 * (3.0**6)

    text = f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG TITLE
%FORMAT(20a4)
two_ion_unit_test
%FLAG POINTERS
%FORMAT(10I8)
{pointers_str}
%FLAG ATOM_NAME
%FORMAT(20a4)
CA  C1  
%FLAG CHARGE
%FORMAT(5E16.8)
{q_amber:16.8E}{-q_amber:16.8E}
%FLAG ATOMIC_NUMBER
%FORMAT(10I8)
       6       6
%FLAG MASS
%FORMAT(5E16.8)
  1.20100000E+01  1.20100000E+01
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NUMBER_EXCLUDED_ATOMS
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
ALA LIG 
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1       2
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
{acoef:16.8E}
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
{bcoef:16.8E}
%FLAG EXCLUDED_ATOMS_LIST
%FORMAT(10I8)
       0       0
%FLAG RADII
%FORMAT(5E16.8)
  1.70000000E+00  1.50000000E+00
%FLAG SCREEN
%FORMAT(5E16.8)
  7.20000000E-01  7.20000000E-01
"""
    path.write_text(text)
    return path


class TestMmpbsaAndEntropySeam:
    """Seam 3: MM-PBSA, decomposition, and entropy accept Å from readers and return kcal/mol."""

    def test_readers_pipe_directly_into_mm_gb_sa_pb_binding_and_decomposition(
        self, tmp_path: Path
    ):
        topo = read_prmtop(str(write_two_ion_prmtop(tmp_path / "two_ion.prmtop")))
        coords = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float64)

        inpcrd_path = write_inpcrd(tmp_path / "two_ion.inpcrd", coords)
        dcd_path = write_dcd(tmp_path / "two_ion.dcd", [coords])
        mdcrd_path = write_mdcrd(tmp_path / "two_ion.mdcrd", [coords])

        inpcrd_coords, _ = read_inpcrd(str(inpcrd_path))
        dcd_coords, _ = DcdReader(str(dcd_path)).read_frame()
        mdcrd_coords = next(MdcrdReader(str(mdcrd_path), n_atoms=2, has_box=False))

        # Analytical nonbonded values at r = 4.0 Å (kcal/mol):
        expected_elec = -332.05221729 / 4.0
        expected_vdw = 4.0 * 0.2 * ((3.0 / 4.0) ** 12 - (3.0 / 4.0) ** 6)
        expected_delta_mm = expected_elec + expected_vdw

        for reader_coords in (inpcrd_coords, dcd_coords, mdcrd_coords):
            mm = compute_mm_energy(topo, reader_coords)
            assert mm.elec == pytest.approx(expected_elec, rel=1e-5)
            assert mm.vdw == pytest.approx(expected_vdw, rel=1e-5)

        # SA: at r = 4.0 Å, spheres of radius (1.7 + 1.4) = 3.1 Å and (1.5 + 1.4) = 2.9 Å
        # overlap (3.1 + 2.9 = 6.0 > 4.0), so SASA must be strictly less than isolated sum.
        isolated_sasa = 4.0 * np.pi * (3.1**2 + 2.9**2)
        sa = compute_sa_energy(
            topo,
            inpcrd_coords,
            SaParams(surface_tension=0.0072, offset=0.0, probe_radius=1.4),
        )
        assert 0.5 * isolated_sasa < sa.total_sasa < 0.9 * isolated_sasa
        assert sa.total == pytest.approx(0.0072 * sa.total_sasa, rel=1e-6)

        # GB and PB: Born radii in Å (~1.5-3.0 Å) and negative solvation energy in kcal/mol.
        gb = compute_gb_energy(topo, inpcrd_coords, GbParams(salt_concentration=0.15))
        born_radii = np.asarray(gb.born_radii())
        assert np.all((born_radii > 1.0) & (born_radii < 5.0))
        assert gb.total < -10.0

        pb = compute_pb_energy(topo, inpcrd_coords, PbParams(grid_spacing=0.5))
        assert pb.total < -10.0

        # Single-frame vs DCD trajectory vs MDCRD trajectory binding energy must all match.
        single = compute_binding_energy_single_frame(
            topo, inpcrd_coords, receptor_residues=[0], ligand_residues=[1]
        )
        from_dcd = compute_binding_energy(
            topo,
            str(dcd_path),
            receptor_residues=[0],
            ligand_residues=[1],
            trajectory_format="dcd",
        )
        from_mdcrd = compute_binding_energy(
            topo,
            str(mdcrd_path),
            receptor_residues=[0],
            ligand_residues=[1],
            trajectory_format="mdcrd",
        )

        assert single.delta_mm == pytest.approx(expected_delta_mm, rel=1e-5)
        assert from_dcd.mean_delta_mm == pytest.approx(single.delta_mm, rel=1e-5)
        assert from_dcd.mean_delta_total == pytest.approx(single.delta_total, rel=1e-4)
        assert from_mdcrd.mean_delta_total == pytest.approx(single.delta_total, rel=1e-3)
        np.testing.assert_allclose(from_dcd.last_frame_coords(), coords, atol=1e-5)

        decomp = decompose_binding_energy(
            topo, inpcrd_coords, receptor_residues=[0], ligand_residues=[1]
        )
        decomp_mm_sum = sum(
            r.vdw + r.elec for r in (*decomp.receptor_residues, *decomp.ligand_residues)
        )
        assert decomp_mm_sum == pytest.approx(expected_delta_mm, rel=1e-5)

    def test_dcd_trajectory_pipes_into_quasi_harmonic_entropy_in_angstroms(
        self, tmp_path: Path
    ):
        rng = np.random.default_rng(7)
        base = np.array(
            [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [1.9, 3.2, 0.0], [1.9, 1.1, 3.0]],
            dtype=np.float64,
        )
        frames = [base + rng.normal(0.0, 0.15, size=base.shape) for _ in range(40)]
        dcd_path = write_dcd(tmp_path / "qh.dcd", frames)

        dcd_traj, _ = DcdReader(str(dcd_path)).read_all()
        masses = np.full(4, 12.01, dtype=np.float64)

        qh_from_dcd = quasi_harmonic_entropy(dcd_traj, masses, temperature=298.15)
        qh_from_angstrom = quasi_harmonic_entropy(
            np.asarray(frames, dtype=np.float32).astype(np.float64),
            masses,
            temperature=298.15,
        )
        assert qh_from_dcd is not None
        assert qh_from_angstrom is not None
        assert qh_from_dcd.minus_tds == pytest.approx(qh_from_angstrom.minus_tds, rel=1e-6)


class TestFingerprintUnitsSeam:
    """Seam 4a: AmberTopology LJ params and fingerprints use Å and kcal/mol."""

    def test_topology_lj_params_and_fingerprints_use_angstrom_and_kcal_mol(
        self, tmp_path: Path
    ):
        prmtop_path = write_two_ion_prmtop(tmp_path / "fp.prmtop")
        topo = read_prmtop(str(prmtop_path))

        np.testing.assert_allclose(topo.sigmas(), [3.0, 3.0], rtol=1e-6)
        np.testing.assert_allclose(topo.epsilons(), [0.2, 0.2], rtol=1e-6)

        coords = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float64)
        dcd_path = write_dcd(tmp_path / "fp.dcd", [coords])
        dcd_coords, _ = DcdReader(str(dcd_path)).read_frame()

        # Analytical LJ (kcal/mol) and Reaction-Field electrostatics (cutoff=10 Å, eps_s=80)
        r = 4.0
        expected_lj = 4.0 * 0.2 * ((3.0 / r) ** 12 - (3.0 / r) ** 6)
        cutoff = 10.0
        eps_s = 80.0
        krf = (1.0 / cutoff**3) * ((eps_s - 1.0) / (2.0 * eps_s + 1.0))
        crf = (1.0 / cutoff) * ((3.0 * eps_s) / (2.0 * eps_s + 1.0))
        expected_elec = 332.05221729 * (1.0 * -1.0) * ((1.0 / r) + krf * (r**2) - crf)

        lj_fp, es_fp = compute_fingerprints(
            dcd_coords,
            np.asarray(topo.charges()),
            np.asarray(topo.sigmas()),
            np.asarray(topo.epsilons()),
            np.array([0], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([1], dtype=np.int64),
        )
        assert lj_fp[0] == pytest.approx(expected_lj, rel=1e-6)
        assert es_fp[0] == pytest.approx(expected_elec, rel=1e-6)

        session = FingerprintSession(str(prmtop_path), str(dcd_path))
        session.set_target_residues([0])
        session.set_binder_residues([1])
        sess_lj, sess_es = session.compute_next_frame()
        assert sess_lj[0] == pytest.approx(expected_lj, rel=1e-6)
        assert sess_es[0] == pytest.approx(expected_elec, rel=1e-6)


def write_three_residue_prmtop(path: Path) -> Path:
    """Write a 3-atom, 3-residue prmtop (ALA, GLY, LIG) with radii [1.7, 1.7, 1.5] Å."""
    pointers = [0] * 28
    pointers[0] = 3   # NATOM
    pointers[1] = 1   # NTYPES
    pointers[11] = 3  # NRES
    pointers_str = " ".join(str(x) for x in pointers)

    text = f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG TITLE
%FORMAT(20a4)
three_residue_test
%FLAG POINTERS
%FORMAT(10I8)
{pointers_str}
%FLAG ATOM_NAME
%FORMAT(20a4)
CA  CA  C1  
%FLAG CHARGE
%FORMAT(5E16.8)
  0.0  0.0  0.0
%FLAG MASS
%FORMAT(5E16.8)
  12.01  12.01  12.01
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
  1  1  1
%FLAG RADII
%FORMAT(5E16.8)
  1.7  1.7  1.5
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
ALA GLY LIG 
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
  1  2  3
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
  1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  0.0
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  0.0
"""
    path.write_text(text)
    return path


class TestSasaAndSelectionSeam:
    """Seam 2: Reader/unwrap/Kabsch outputs pipe directly into SASA (Å²) and within selections (Å)."""

    def test_readers_unwrap_and_kabsch_pipe_into_sasa_with_analytical_areas(
        self, tmp_path: Path
    ):
        topo = read_prmtop(str(write_two_ion_prmtop(tmp_path / "sasa.prmtop")))

        # Analytical spherical-cap exposed areas for R1 = 1.7 + 1.4 = 3.1 Å and
        # R2 = 1.5 + 1.4 = 2.9 Å at center separation d = 3.0 Å:
        #   h1 = 3.1 - (3.0^2 + 3.1^2 - 2.9^2) / (2 * 3.0) = 1.4 Å -> A1 = 4π*3.1^2 - 2π*3.1*1.4 = 29.76π Å²
        #   h2 = 2.9 - (3.0^2 + 2.9^2 - 3.1^2) / (2 * 3.0) = 1.6 Å -> A2 = 4π*2.9^2 - 2π*2.9*1.6 = 24.36π Å²
        expected_a1 = 29.76 * np.pi
        expected_a2 = 24.36 * np.pi
        expected_occluded_total = 54.12 * np.pi

        occluded_coords = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
        inpcrd_path = write_inpcrd(tmp_path / "occ.inpcrd", occluded_coords)
        dcd_path = write_dcd(tmp_path / "occ.dcd", [occluded_coords])
        mdcrd_path = write_mdcrd(tmp_path / "occ.mdcrd", [occluded_coords])

        for reader_coords in (
            read_inpcrd(str(inpcrd_path))[0],
            DcdReader(str(dcd_path)).read_frame()[0],
            next(MdcrdReader(str(mdcrd_path), n_atoms=2, has_box=False)),
        ):
            sasa = compute_sasa_from_topology(topo, reader_coords)
            np.testing.assert_allclose(
                sasa["per_atom"], [expected_a1, expected_a2], rtol=0.02
            )
            assert sasa["total"] == pytest.approx(expected_occluded_total, rel=0.02)

        # Also verify explicit calculate_sasa + get_radii_array("C", "O") -> [1.70, 1.52] Å
        radii_co = get_radii_array(["C", "O"])
        np.testing.assert_allclose(radii_co, [1.70, 1.52])
        isolated_coords, _ = read_inpcrd(
            str(
                write_inpcrd(
                    tmp_path / "iso.inpcrd",
                    np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float64),
                )
            )
        )
        iso_sasa = calculate_sasa(
            isolated_coords, radii_co, np.array([0, 1], dtype=np.int64)
        )
        assert iso_sasa["total"] == pytest.approx(
            4.0 * np.pi * ((1.70 + 1.4) ** 2 + (1.52 + 1.4) ** 2), rel=0.02
        )

        # End-to-end PBC unwrap -> Kabsch align -> trajectory SASA:
        # Frame 0: atoms 3.0 Å apart near x = 18 Å inside a 20 Å box.
        # Frame 1: translated +4.0 Å in x so atom 0 wraps to x = 2.0 Å while atom 1 is at 19.0 Å.
        frame0 = np.array([[18.0, 5.0, 5.0], [15.0, 5.0, 5.0]], dtype=np.float64)
        frame1_wrapped = np.array([[2.0, 5.0, 5.0], [19.0, 5.0, 5.0]], dtype=np.float64)
        wrapped_dcd = write_dcd(
            tmp_path / "wrapped.dcd",
            [frame0, frame1_wrapped],
            [(20.0, 20.0, 20.0), (20.0, 20.0, 20.0)],
        )

        unwrapped, _boxes = unwrap_dcd(str(wrapped_dcd))
        aligned = kabsch_align(unwrapped, unwrapped[0], np.array([0, 1], dtype=np.int64))
        np.testing.assert_allclose(aligned[1], frame0, atol=1e-5)

        traj_sasa = compute_sasa_trajectory_from_topology(topo, aligned)
        np.testing.assert_allclose(
            traj_sasa["total"],
            [expected_occluded_total, expected_occluded_total],
            rtol=0.02,
        )

    def test_readers_pipe_into_within_selection_and_positions(self, tmp_path: Path):
        topo = read_prmtop(str(write_three_residue_prmtop(tmp_path / "sel.prmtop")))
        # ALA at x=0 (4.0 Å from LIG), GLY at x=12 (8.0 Å from LIG), LIG at x=4.0 Å
        coords = np.array(
            [[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        inpcrd_path = write_inpcrd(tmp_path / "sel.inpcrd", coords)
        dcd_path = write_dcd(tmp_path / "sel.dcd", [coords])
        mdcrd_path = write_mdcrd(tmp_path / "sel.mdcrd", [coords])

        for reader_coords in (
            read_inpcrd(str(inpcrd_path))[0],
            DcdReader(str(dcd_path)).read_frame()[0],
            next(MdcrdReader(str(mdcrd_path), n_atoms=3, has_box=False)),
        ):
            sel = topo.select(
                "protein and within 5.0 of resname LIG", coordinates=reader_coords
            )
            assert list(sel.indices) == [0]
            assert list(sel.unique_residue_names) == ["ALA"]
            np.testing.assert_allclose(sel.positions, [[0.0, 0.0, 0.0]], atol=1e-3)
            np.testing.assert_allclose(sel.radii, [1.7], atol=1e-6)

            atom_indices = topo.select_atoms(
                "protein and within 5.0 of resname LIG", coordinates=reader_coords
            )
            assert atom_indices == [0]


def write_bonded_dimer_prmtop(path: Path) -> Path:
    """Write a 2-atom harmonic-bond prmtop (k=300 kcal/(mol·Å²), r0=1.50 Å, zero nonbonded)."""
    pointers = [0] * 28
    pointers[0] = 2   # NATOM
    pointers[1] = 1   # NTYPES
    pointers[3] = 1   # MBONA (1 bond without H)
    pointers[10] = 2  # NEXT
    pointers[11] = 1  # NRES
    pointers[12] = 1  # NBONA
    pointers[15] = 1  # NUMBND
    pointers_str = "".join(f"{x:8d}" for x in pointers[:10]) + "\n"
    pointers_str += "".join(f"{x:8d}" for x in pointers[10:20]) + "\n"
    pointers_str += "".join(f"{x:8d}" for x in pointers[20:])

    text = f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG TITLE
%FORMAT(20a4)
bonded_dimer_test
%FLAG POINTERS
%FORMAT(10I8)
{pointers_str}
%FLAG ATOM_NAME
%FORMAT(20a4)
C1  C2  
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.20100000E+01  1.20100000E+01
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NUMBER_EXCLUDED_ATOMS
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
DIM 
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  3.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  1.50000000E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)

%FLAG BONDS_WITHOUT_HYDROGEN
%FORMAT(10I8)
       0       3       1
%FLAG ANGLES_INC_HYDROGEN
%FORMAT(10I8)

%FLAG ANGLES_WITHOUT_HYDROGEN
%FORMAT(10I8)

%FLAG DIHEDRALS_INC_HYDROGEN
%FORMAT(10I8)

%FLAG DIHEDRALS_WITHOUT_HYDROGEN
%FORMAT(10I8)

%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  0.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  0.00000000E+00
%FLAG EXCLUDED_ATOMS_LIST
%FORMAT(10I8)
       2       0
%FLAG RADII
%FORMAT(5E16.8)
  1.70000000E+00  1.70000000E+00
%FLAG SCREEN
%FORMAT(5E16.8)
  7.20000000E-01  7.20000000E-01
"""
    path.write_text(text)
    return path


class TestBuilderMinimizeAndScorersSeam:
    """Seam 4b: SystemBuilder, minimize, ipSAE, and AM1 charges share Å and kcal/mol with readers."""

    def test_system_builder_box_dimensions_match_read_inpcrd(self, tmp_path: Path):
        peptide_pdb = (
            Path(__file__).parent.parent
            / "crates"
            / "tleap"
            / "tests"
            / "fixtures"
            / "ff19sb_peptide"
            / "peptide.pdb"
        )
        builder = SystemBuilder()
        builder.load_protein_ff19sb()
        builder.load_water_opc()
        system = builder.load_pdb(str(peptide_pdb))
        builder.solvate_box(system, buffer=4.0)

        assert system.box_dimensions is not None
        assert all(d > 10.0 for d in system.box_dimensions)

        prmtop_out = tmp_path / "built.prmtop"
        inpcrd_out = tmp_path / "built.inpcrd"
        builder.write_amber(system, str(prmtop_out), str(inpcrd_out))

        positions, box = read_inpcrd(str(inpcrd_out))
        assert positions.shape == (system.n_atoms, 3)
        np.testing.assert_allclose(box, system.box_dimensions, rtol=1e-5)

    def test_minimize_output_pipes_into_read_inpcrd_and_mm_energy(self, tmp_path: Path):
        prmtop_path = write_bonded_dimer_prmtop(tmp_path / "dimer.prmtop")
        init_coords = np.array([[0.0, 0.0, 0.0], [1.80, 0.0, 0.0]], dtype=np.float64)
        init_inpcrd = write_inpcrd(tmp_path / "init.inpcrd", init_coords)
        min_inpcrd = tmp_path / "min.inpcrd"

        topo = read_prmtop(str(prmtop_path))
        read_init, _ = read_inpcrd(str(init_inpcrd))
        # E_bond = k * (r - r0)^2 = 300.0 * (1.80 - 1.50)^2 = 27.0 kcal/mol
        assert compute_mm_energy(topo, read_init).bond == pytest.approx(27.0, rel=1e-5)

        result = minimize(
            str(prmtop_path),
            str(init_inpcrd),
            config=MinimizeConfig(max_cycles=200, convergence_rms=1e-4),
            output=str(min_inpcrd),
        )
        assert result.final_energy == pytest.approx(0.0, abs=1e-3)

        min_coords, _ = read_inpcrd(str(min_inpcrd))
        equil_dist = float(np.linalg.norm(min_coords[1] - min_coords[0]))
        assert equil_dist == pytest.approx(1.50, abs=5e-3)
        assert compute_mm_energy(topo, min_coords).bond == pytest.approx(
            result.final_energy, abs=1e-3
        )

    def test_read_inpcrd_pipes_into_ipsae_from_arrays_and_am1_charges(
        self, tmp_path: Path
    ):
        ca_coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [0.0, 6.0, 0.0],
                [3.8, 6.0, 0.0],
            ],
            dtype=np.float64,
        )
        pdb_lines = [
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C",
            "ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00 85.00           C",
            "ATOM      3  CA  ALA B   1       0.000   6.000   0.000  1.00 88.00           C",
            "ATOM      4  CA  ALA B   2       3.800   6.000   0.000  1.00 82.00           C",
            "END",
        ]
        pdb_path = tmp_path / "complex.pdb"
        pdb_path.write_text("\n".join(pdb_lines) + "\n")
        ca_inpcrd = write_inpcrd(tmp_path / "complex.inpcrd", ca_coords)

        plddt = np.array([90.0, 85.0, 88.0, 82.0], dtype=np.float64)
        pae = np.full(16, 3.0, dtype=np.float64)

        from_pdb = compute_ipsae(str(pdb_path), plddt, pae)
        inpcrd_ca, _ = read_inpcrd(str(ca_inpcrd))
        from_arrays = compute_ipsae_from_arrays(
            inpcrd_ca,
            ["A", "A", "B", "B"],
            {"A": "protein", "B": "protein"},
            plddt,
            pae,
        )
        assert from_arrays["max_pairs"][0]["pDockQ"] > 0.0
        for key in ("pDockQ", "pDockQ2", "LIS", "ipTM", "ipSAE"):
            assert from_arrays["max_pairs"][0][key] == pytest.approx(
                from_pdb["max_pairs"][0][key], rel=1e-6
            )

        water_angstrom = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]],
            dtype=np.float64,
        )
        water_inpcrd = write_inpcrd(tmp_path / "water.inpcrd", water_angstrom)
        water_from_reader, _ = read_inpcrd(str(water_inpcrd))
        atomic_numbers = np.array([8, 1, 1], dtype=np.int64)

        charges = compute_am1_charges(atomic_numbers, water_from_reader, charge=0)
        direct_charges = compute_am1_charges(atomic_numbers, water_angstrom, charge=0)
        np.testing.assert_allclose(charges, direct_charges, atol=1e-6)
        assert charges[0] < -0.3
        assert charges[1] > 0.15
        assert np.sum(charges) == pytest.approx(0.0, abs=1e-6)



