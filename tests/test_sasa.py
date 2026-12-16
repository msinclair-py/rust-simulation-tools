"""Tests for SASA (Solvent Accessible Surface Area) calculations."""

import numpy as np
import pytest
from rust_simulation_tools import (
    calculate_sasa,
    calculate_residue_sasa,
    calculate_total_sasa,
    calculate_sasa_trajectory,
    compute_sasa_from_topology,
    compute_sasa_trajectory_from_topology,
    get_vdw_radius,
    get_radii_array,
    read_prmtop,
)


class TestImports:
    """Test that all SASA functions can be imported."""

    def test_imports(self):
        """Test that all functions are importable."""
        assert callable(calculate_sasa)
        assert callable(calculate_residue_sasa)
        assert callable(calculate_total_sasa)
        assert callable(calculate_sasa_trajectory)
        assert callable(compute_sasa_from_topology)
        assert callable(compute_sasa_trajectory_from_topology)
        assert callable(get_vdw_radius)
        assert callable(get_radii_array)


class TestVdwRadii:
    """Test VDW radius lookup functions."""

    def test_get_vdw_radius_common_elements(self):
        """Test VDW radius lookup for common elements."""
        test_cases = [
            ('C', 1.70),
            ('N', 1.55),
            ('O', 1.52),
            ('H', 1.20),
            ('S', 1.80),
            ('P', 1.80),
        ]
        for element, expected in test_cases:
            radius = get_vdw_radius(element)
            assert radius == expected, f"{element} radius {radius} != expected {expected}"

    def test_get_vdw_radius_case_insensitive(self):
        """Test that element lookup is case insensitive."""
        assert get_vdw_radius('c') == get_vdw_radius('C')
        assert get_vdw_radius('n') == get_vdw_radius('N')
        assert get_vdw_radius('o') == get_vdw_radius('O')

    def test_get_radii_array(self):
        """Test batch radius lookup with get_radii_array."""
        elements = ['C', 'N', 'O', 'H', 'S']
        radii = get_radii_array(elements)

        assert len(radii) == len(elements)
        assert radii[0] == 1.70  # C
        assert radii[1] == 1.55  # N
        assert radii[2] == 1.52  # O
        assert radii[3] == 1.20  # H
        assert radii[4] == 1.80  # S

    def test_get_radii_array_mixed_case(self):
        """Test that get_radii_array handles mixed case."""
        elements = ['C', 'c', 'N', 'n']
        radii = get_radii_array(elements)

        assert radii[0] == radii[1]  # C == c
        assert radii[2] == radii[3]  # N == n


class TestSingleAtomSasa:
    """Test SASA calculations for isolated atoms."""

    def test_single_atom_sasa(self):
        """Test SASA of a single isolated atom matches analytical result."""
        coords = np.array([[0.0, 0.0, 0.0]])
        radii = np.array([get_vdw_radius('C')])  # 1.7 Angstrom
        residue_indices = np.array([0])

        result = calculate_sasa(coords, radii, residue_indices)

        # Analytical: 4*pi*(vdw_radius + probe_radius)^2 = 4*pi*(1.7 + 1.4)^2 ≈ 120.76 A^2
        expected = 4 * np.pi * (1.7 + 1.4)**2
        error = abs(result['total'] - expected) / expected * 100

        assert error < 5.0, f"Error {error:.2f}% exceeds 5% threshold"

    def test_two_distant_atoms(self):
        """Test SASA of two atoms far apart (no interaction)."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0]
        ])
        radii = np.array([1.7, 1.7])
        residue_indices = np.array([0, 1])

        result = calculate_sasa(coords, radii, residue_indices)

        # Each atom should have full SASA
        single_atom_sasa = 4 * np.pi * (1.7 + 1.4)**2
        expected = 2 * single_atom_sasa
        error = abs(result['total'] - expected) / expected * 100

        assert error < 5.0, f"Error {error:.2f}% exceeds 5% threshold"


class TestSasaOcclusion:
    """Test SASA calculations with atomic occlusion."""

    def test_two_close_atoms_have_reduced_sasa(self):
        """Test that two close atoms have less SASA than two distant atoms."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0]  # Close enough for partial occlusion
        ])
        radii = np.array([1.7, 1.7])
        residue_indices = np.array([0, 1])

        result = calculate_sasa(coords, radii, residue_indices)

        single_atom_sasa = 4 * np.pi * (1.7 + 1.4)**2
        max_total = 2 * single_atom_sasa

        assert result['total'] < max_total * 0.95, \
            f"No occlusion detected: {result['total']:.2f} >= {max_total * 0.95:.2f}"

    def test_buried_atom_has_less_sasa(self):
        """Test that a central atom surrounded by neighbors is more buried."""
        # Central atom surrounded by 6 neighbors
        coords = np.array([
            [0.0, 0.0, 0.0],    # Central atom
            [3.5, 0.0, 0.0],
            [-3.5, 0.0, 0.0],
            [0.0, 3.5, 0.0],
            [0.0, -3.5, 0.0],
            [0.0, 0.0, 3.5],
            [0.0, 0.0, -3.5],
        ])
        radii = np.full(7, 1.7)
        residue_indices = np.arange(7)

        result = calculate_sasa(coords, radii, residue_indices)

        central_sasa = result['per_atom'][0]
        peripheral_mean = result['per_atom'][1:].mean()

        assert central_sasa < peripheral_mean, \
            f"Central atom SASA {central_sasa:.2f} should be < peripheral mean {peripheral_mean:.2f}"


class TestPerResidueSasa:
    """Test per-residue SASA aggregation."""

    def test_per_residue_equals_sum_of_atoms(self):
        """Test that per-residue SASA equals sum of per-atom SASA."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [100.0, 0.0, 0.0],
        ])
        radii = np.array([1.7, 1.5, 1.7])
        residue_indices = np.array([0, 0, 1])  # First two in res 0, third in res 1

        result = calculate_sasa(coords, radii, residue_indices)

        res0_sasa = result['per_residue'][0]
        res1_sasa = result['per_residue'][1]
        atom0_sasa = result['per_atom'][0]
        atom1_sasa = result['per_atom'][1]
        atom2_sasa = result['per_atom'][2]

        assert abs(res0_sasa - (atom0_sasa + atom1_sasa)) < 0.01, \
            f"Residue 0: {res0_sasa} != {atom0_sasa} + {atom1_sasa}"
        assert abs(res1_sasa - atom2_sasa) < 0.01, \
            f"Residue 1: {res1_sasa} != {atom2_sasa}"


class TestSasaFunctions:
    """Test different SASA calculation functions give consistent results."""

    def test_functions_consistency(self):
        """Test that calculate_sasa, calculate_residue_sasa, and calculate_total_sasa are consistent."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
        ])
        radii = np.array([1.7, 1.7])
        residue_indices = np.array([0, 1])

        full_result = calculate_sasa(coords, radii, residue_indices)
        residue_result = calculate_residue_sasa(coords, radii, residue_indices)
        total_result = calculate_total_sasa(coords, radii)

        assert abs(full_result['total'] - total_result) < 0.01, \
            f"Total mismatch: {full_result['total']} != {total_result}"
        assert abs(full_result['per_residue'][0] - residue_result[0]) < 0.01, \
            f"Residue 0 mismatch"
        assert abs(full_result['per_residue'][1] - residue_result[1]) < 0.01, \
            f"Residue 1 mismatch"


class TestProbeRadius:
    """Test different probe radii."""

    def test_sasa_increases_with_probe_radius(self):
        """Test that SASA increases with larger probe radius."""
        coords = np.array([[0.0, 0.0, 0.0]])
        radii = np.array([1.5])

        probe_radii = [0.0, 1.0, 1.4, 2.0]
        results = []

        for probe_r in probe_radii:
            sasa = calculate_total_sasa(coords, radii, probe_radius=probe_r)
            results.append(sasa)

        for i in range(len(results) - 1):
            assert results[i] < results[i+1], \
                f"SASA should increase with probe radius: {results[i]} >= {results[i+1]}"


class TestSpherePoints:
    """Test different sphere point densities."""

    def test_sphere_point_convergence(self):
        """Test that results converge with more sphere points."""
        coords = np.array([[0.0, 0.0, 0.0]])
        radii = np.array([1.5])

        point_counts = [92, 162, 242, 480, 960]
        results = []

        for n_points in point_counts:
            sasa = calculate_total_sasa(coords, radii, n_sphere_points=n_points)
            results.append(sasa)

        # Results should converge - standard deviation should be small
        std = np.std(results)
        assert std < 2.0, f"Poor convergence with std = {std:.2f}"


class TestTrajectory:
    """Test trajectory-based SASA calculations."""

    def test_calculate_sasa_trajectory(self):
        """Test SASA calculation over multiple frames."""
        n_frames = 3
        n_atoms = 5

        # Create random coordinates for each frame
        np.random.seed(42)
        coords = np.random.randn(n_frames, n_atoms, 3) * 5.0
        radii = np.full(n_atoms, 1.7)
        residue_indices = np.arange(n_atoms)

        result = calculate_sasa_trajectory(coords, radii, residue_indices)

        # Result should be a dict with 'per_atom', 'per_residue', 'total'
        assert isinstance(result, dict), "Result should be a dictionary"
        assert 'per_atom' in result, "Result should contain 'per_atom'"
        assert 'per_residue' in result, "Result should contain 'per_residue'"
        assert 'total' in result, "Result should contain 'total'"

        # per_atom is returned as a flat array (n_frames * n_atoms,)
        # that can be reshaped to (n_frames, n_atoms)
        per_atom = result['per_atom']
        assert per_atom.shape == (n_frames * n_atoms,), \
            f"Expected per_atom shape ({n_frames * n_atoms},), got {per_atom.shape}"

        # Verify it can be reshaped to (n_frames, n_atoms)
        per_atom_reshaped = per_atom.reshape(n_frames, n_atoms)
        assert per_atom_reshaped.shape == (n_frames, n_atoms)

        # total should have shape (n_frames,)
        total = result['total']
        assert total.shape == (n_frames,), \
            f"Expected total shape ({n_frames},), got {total.shape}"

        # per_residue should be a list of n_frames dicts
        per_residue = result['per_residue']
        assert isinstance(per_residue, list), "per_residue should be a list"
        assert len(per_residue) == n_frames, \
            f"Expected {n_frames} per_residue entries, got {len(per_residue)}"

        # All values should be non-negative
        assert np.all(per_atom >= 0), "SASA values should be non-negative"
        assert np.all(total >= 0), "Total SASA values should be non-negative"

    def test_trajectory_matches_frame_by_frame(self):
        """Test that trajectory SASA matches frame-by-frame calculation."""
        n_frames = 3
        n_atoms = 4

        np.random.seed(123)
        coords = np.random.randn(n_frames, n_atoms, 3) * 5.0
        radii = np.full(n_atoms, 1.6)
        residue_indices = np.arange(n_atoms)

        # Calculate using trajectory function
        traj_result = calculate_sasa_trajectory(coords, radii, residue_indices)

        # Reshape per_atom to (n_frames, n_atoms)
        traj_per_atom = traj_result['per_atom'].reshape(n_frames, n_atoms)

        # Calculate frame by frame
        for frame_idx in range(n_frames):
            frame_coords = coords[frame_idx]
            single_result = calculate_sasa(frame_coords, radii, residue_indices)

            # Per-atom SASA should match
            np.testing.assert_allclose(
                traj_per_atom[frame_idx],
                single_result['per_atom'],
                rtol=1e-5,
                err_msg=f"Frame {frame_idx} per-atom SASA mismatch"
            )

            # Total SASA should match
            np.testing.assert_allclose(
                traj_result['total'][frame_idx],
                single_result['total'],
                rtol=1e-5,
                err_msg=f"Frame {frame_idx} total SASA mismatch"
            )


class TestPerformance:
    """Test performance on larger systems."""

    @pytest.mark.parametrize("n_atoms", [100, 500])
    def test_performance_scales(self, n_atoms):
        """Test that SASA calculation handles larger systems."""
        np.random.seed(42)
        coords = np.random.randn(n_atoms, 3) * 10.0
        radii = np.random.uniform(1.2, 1.9, n_atoms)
        residue_indices = np.arange(n_atoms)

        result = calculate_sasa(coords, radii, residue_indices, n_sphere_points=480)

        assert result['total'] > 0, "Total SASA should be positive"
        assert len(result['per_atom']) == n_atoms
        assert len(result['per_residue']) == n_atoms


@pytest.fixture
def three_atom_topology(tmp_path):
    """Minimal 3-atom, 2-residue topology with known radii (1.7, 1.5, 1.7 Å)."""
    pointers = [0] * 28
    pointers[0] = 3   # NATOM
    pointers[1] = 1   # NTYPES
    pointers[11] = 2  # NRES
    pointers_str = " ".join(str(x) for x in pointers)

    prmtop_text = f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG TITLE
%FORMAT(20a4)
three_atom_test
%FLAG POINTERS
%FORMAT(10I8)
{pointers_str}
%FLAG ATOM_NAME
%FORMAT(20a4)
C1  O1  C2  
%FLAG CHARGE
%FORMAT(5E16.8)
  0.0  0.0  0.0
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
  1  1  1
%FLAG RADII
%FORMAT(5E16.8)
  1.7  1.5  1.7
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
RES1RES2
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
  1  3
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
    path = tmp_path / "three_atom.prmtop"
    path.write_text(prmtop_text)
    return read_prmtop(str(path))


class TestTopologySasa:
    """Test topology-backed SASA entry points."""

    def test_compute_sasa_from_topology_isolated_and_occluded(self, three_atom_topology):
        """compute_sasa_from_topology matches analytical isolated areas and calculate_sasa."""
        isolated_coords = np.array([
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [200.0, 0.0, 0.0],
        ])
        isolated = compute_sasa_from_topology(three_atom_topology, isolated_coords)

        area_17 = 4 * np.pi * (1.7 + 1.4) ** 2
        area_15 = 4 * np.pi * (1.5 + 1.4) ** 2
        np.testing.assert_allclose(
            isolated["per_atom"], [area_17, area_15, area_17], rtol=0.02
        )
        np.testing.assert_allclose(
            isolated["per_residue"], [area_17 + area_15, area_17], rtol=0.02
        )
        np.testing.assert_allclose(
            isolated["total"], 2 * area_17 + area_15, rtol=0.02
        )

        occluded_coords = np.array([
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [3.2, 1.5, 0.0],
        ])
        from_topo = compute_sasa_from_topology(
            three_atom_topology, occluded_coords, probe_radius=1.2, n_sphere_points=480
        )
        direct = calculate_sasa(
            occluded_coords,
            np.array([1.7, 1.5, 1.7]),
            np.array([0, 0, 1]),
            probe_radius=1.2,
            n_sphere_points=480,
        )
        np.testing.assert_allclose(from_topo["per_atom"], direct["per_atom"])
        np.testing.assert_allclose(from_topo["per_residue"], direct["per_residue"])
        assert from_topo["total"] == pytest.approx(direct["total"])

    def test_compute_sasa_trajectory_from_topology(self, three_atom_topology):
        """compute_sasa_trajectory_from_topology matches analytical areas and calculate_sasa_trajectory."""
        traj = np.array([
            [
                [0.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
                [200.0, 0.0, 0.0],
            ],
            [
                [0.0, 0.0, 0.0],
                [2.5, 0.0, 0.0],
                [3.2, 1.5, 0.0],
            ],
        ])
        from_topo = compute_sasa_trajectory_from_topology(
            three_atom_topology, traj, probe_radius=1.4, n_sphere_points=960
        )

        area_17 = 4 * np.pi * (1.7 + 1.4) ** 2
        area_15 = 4 * np.pi * (1.5 + 1.4) ** 2
        assert from_topo["per_atom"].shape == (6,)
        assert from_topo["total"].shape == (2,)
        assert len(from_topo["per_residue"]) == 2
        np.testing.assert_allclose(
            from_topo["per_atom"][:3], [area_17, area_15, area_17], rtol=0.02
        )
        assert from_topo["per_residue"][0][0] == pytest.approx(area_17 + area_15, rel=0.02)
        assert from_topo["per_residue"][0][1] == pytest.approx(area_17, rel=0.02)
        assert from_topo["total"][1] < from_topo["total"][0]

        direct = calculate_sasa_trajectory(
            traj,
            np.array([1.7, 1.5, 1.7]),
            np.array([0, 0, 1]),
            probe_radius=1.4,
            n_sphere_points=960,
        )
        np.testing.assert_allclose(from_topo["per_atom"], direct["per_atom"])
        np.testing.assert_allclose(from_topo["total"], direct["total"])
        for frame_idx in range(2):
            assert set(from_topo["per_residue"][frame_idx].keys()) == {0, 1}
            for res_idx in (0, 1):
                assert from_topo["per_residue"][frame_idx][res_idx] == pytest.approx(
                    direct["per_residue"][frame_idx][res_idx]
                )

    def test_subset_sasa_isolated_vs_in_context_and_solvent_stripping(self, tmp_path):
        """Subset SASA supports Selection, VMD str, atom/residue indices, and isolated vs occluded modes."""
        pointers = [0] * 28
        pointers[0] = 4   # NATOM
        pointers[1] = 1   # NTYPES
        pointers[11] = 4  # NRES
        pointers_str = " ".join(str(x) for x in pointers)
        prmtop_text = f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG TITLE
%FORMAT(20a4)
solvated_sasa
%FLAG POINTERS
%FORMAT(10I8)
{pointers_str}
%FLAG ATOM_NAME
%FORMAT(20a4)
CA  C1  O   Na+ 
%FLAG CHARGE
%FORMAT(5E16.8)
  0.0  0.0  0.0  0.0
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
  1  1  1  1
%FLAG RADII
%FORMAT(5E16.8)
  1.7  1.7  1.7  1.7
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
ALA LIG WAT Na+ 
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
  1  2  3  4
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
        path = tmp_path / "solvated_sasa.prmtop"
        path.write_text(prmtop_text)
        topo = read_prmtop(str(path))

        r_ext = 3.1
        coords = np.array([
            [0.0, 0.0, 0.0],     # res 0 ALA
            [r_ext, 0.0, 0.0],   # res 1 LIG
            [-r_ext, 0.0, 0.0],  # res 2 WAT (solvent -> stripped from default context)
            [0.0, r_ext, 0.0],   # res 3 Na+ (mobile ion -> stripped from default context)
        ])
        full_sphere = 4 * np.pi * r_ext**2
        one_cap_occluded = 3 * np.pi * r_ext**2

        lig_sel = topo.select("resname LIG")
        iso = compute_sasa_from_topology(topo, coords, selection=lig_sel, in_context=False, n_sphere_points=2000)
        assert iso["per_atom"].shape == (1,)
        assert iso["per_residue"].shape == (4,)
        assert iso["total"] == pytest.approx(full_sphere, rel=0.015)
        assert iso["per_residue"][1] == pytest.approx(iso["total"])
        assert iso["per_residue"][0] == 0.0
        assert iso["per_residue"][2] == 0.0

        with pytest.raises(ValueError, match="in_context"):
            compute_sasa_from_topology(topo, coords, selection=lig_sel, in_context=False, context="all")
        with pytest.raises(ValueError, match="target selection"):
            compute_sasa_from_topology(topo, coords, in_context=True)

        # In-context on ALA: occluded by LIG (3π R²), NOT by WAT or Na+!
        occ = compute_sasa_from_topology(
            topo, coords, residue_indices=[0], in_context=True, n_sphere_points=2000
        )
        assert occ["per_residue"].shape == (4,)
        assert occ["total"] == pytest.approx(one_cap_occluded, rel=0.015)

        # Custom context="all" includes WAT and Na+ as occluders
        occ_all = compute_sasa_from_topology(
            topo, coords, selection="resname ALA", in_context=True, context="all", n_sphere_points=2000
        )
        assert occ_all["total"] < one_cap_occluded * 0.7

        # Trajectory subset SASA (2 frames: close vs separated)
        far_coords = coords.copy()
        far_coords[1] = [100.0, 0.0, 0.0]
        traj = np.stack([coords, far_coords])
        traj_occ = compute_sasa_trajectory_from_topology(
            topo, traj, selection=[0], in_context=True, n_sphere_points=2000
        )
        assert traj_occ["per_atom"].shape == (2,)
        assert traj_occ["total"][0] == pytest.approx(one_cap_occluded, rel=0.015)
        assert traj_occ["total"][1] == pytest.approx(full_sphere, rel=0.015)
        assert set(traj_occ["per_residue"][0].keys()) == {0}

        # Array-level calculate_sasa / calculate_total_sasa subset modes (Selection, atom indices, context)
        arr_iso = calculate_total_sasa(
            coords, np.full(4, 1.7), selection=lig_sel, in_context=False, n_sphere_points=2000
        )
        arr_total_occ = calculate_total_sasa(
            coords,
            np.full(4, 1.7),
            selection=[0],
            in_context=True,
            context=[1],
            n_sphere_points=2000,
        )
        arr_occ = calculate_sasa(
            coords, np.full(4, 1.7), np.arange(4), selection=[0], in_context=True, context=[1], n_sphere_points=2000
        )
        assert arr_iso == pytest.approx(full_sphere, rel=0.015)
        assert arr_total_occ == pytest.approx(one_cap_occluded, rel=0.015)
        assert arr_occ["total"] == pytest.approx(one_cap_occluded, rel=0.015)
        assert arr_occ["per_residue"].shape == (4,)

        # Non-ascending and duplicate indices in array-backed calculate_sasa canonicalize cleanly
        canon = calculate_sasa(
            coords, np.array([1.7, 1.2, 1.7, 1.7]), np.arange(4), selection=[1, 0, 1], n_sphere_points=2000
        )
        expected_canon = calculate_sasa(
            coords, np.array([1.7, 1.2, 1.7, 1.7]), np.arange(4), selection=[0, 1], n_sphere_points=2000
        )
        np.testing.assert_allclose(canon["per_atom"], expected_canon["per_atom"])

        with pytest.raises(ValueError, match="target selection"):
            calculate_total_sasa(coords, np.full(4, 1.7), in_context=True)

    def test_non_contiguous_strided_and_invalid_shape(self):
        """F-contiguous/strided inputs match C-contiguous; shape[-1] != 3 raises ValueError."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.5, 0.0],
        ], dtype=np.float64)
        radii = np.array([1.7, 1.5, 1.8], dtype=np.float64)
        res = np.array([0, 0, 1], dtype=np.int64)

        expected = calculate_sasa(coords, radii, res, n_sphere_points=200)
        coords_f = np.asfortranarray(coords)
        radii_s = np.repeat(radii, 2)[::2]
        got = calculate_sasa(coords_f, radii_s, res, n_sphere_points=200)
        np.testing.assert_allclose(got["per_atom"], expected["per_atom"], atol=1e-12)
        assert got["total"] == pytest.approx(expected["total"], abs=1e-12)

        traj = np.stack([coords, coords + 0.5])
        expected_traj = calculate_sasa_trajectory(traj, radii, res, n_sphere_points=200)
        got_traj = calculate_sasa_trajectory(np.asfortranarray(traj), radii_s, res, n_sphere_points=200)
        np.testing.assert_allclose(got_traj["total"], expected_traj["total"], atol=1e-12)

        bad_coords = np.zeros((3, 2), dtype=np.float64)
        bad_traj = np.zeros((2, 3, 4), dtype=np.float64)
        with pytest.raises(ValueError):
            calculate_sasa(bad_coords, radii, res)
        with pytest.raises(ValueError):
            calculate_total_sasa(bad_coords, radii)
        with pytest.raises(ValueError):
            calculate_sasa_trajectory(bad_traj, radii, res)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
