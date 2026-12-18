import numpy as np
import pytest
from rust_simulation_tools import read_prmtop, unwrap_system


class TestUnwrapSystem:
    """Test suite for trajectory unwrapping implementation."""

    def test_no_unwrapping_needed(self):
        """Test that coordinates inside box remain unchanged."""
        # Single molecule that doesn't cross boundaries
        trajectory = np.array([[
            [1.0, 1.0, 1.0],
            [1.5, 1.0, 1.0],
            [1.0, 1.5, 1.0],
        ]], dtype=np.float64)

        box = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)
        fragments = np.array([0, 0, 0])

        unwrapped = unwrap_system(trajectory, box, fragments)

        assert np.allclose(unwrapped[0], trajectory[0]), \
            "Coordinates not crossing boundaries should remain unchanged"

    def test_simple_boundary_crossing(self):
        """Test unwrapping when molecule crosses periodic boundary."""
        # Create a molecule that crosses the boundary between frames
        box_size = 10.0

        # Frame 0: molecule near right boundary
        frame0 = np.array([
            [9.0, 5.0, 5.0],
            [9.5, 5.0, 5.0],
        ], dtype=np.float64)

        # Frame 1: molecule wrapped to left side (crossed boundary)
        frame1 = np.array([
            [0.2, 5.0, 5.0],  # Wrapped from 10.2
            [0.7, 5.0, 5.0],  # Wrapped from 10.7
        ], dtype=np.float64)

        trajectory = np.array([frame0, frame1], dtype=np.float64)

        box = np.array([[box_size, box_size, box_size]] * 2, dtype=np.float64)
        fragments = np.array([0, 0])

        unwrapped = unwrap_system(trajectory, box, fragments)

        # Frame 0 should be unchanged
        assert np.allclose(unwrapped[0], frame0)

        # Frame 1 should be unwrapped (shifted by +box_size in x)
        expected_frame1 = frame1 + np.array([box_size, 0, 0])
        assert np.allclose(unwrapped[1], expected_frame1, atol=1e-10), \
            f"Expected {expected_frame1}, got {unwrapped[1]}"

    def test_multiple_frames_crossing(self):
        """Test unwrapping across multiple frames."""
        box_size = 10.0

        # Molecule moving continuously, crossing boundary multiple times
        trajectory = np.array([
            [[2.0, 5.0, 5.0]],  # Frame 0
            [[6.0, 5.0, 5.0]],  # Frame 1: moved right (delta=4.0)
            [[0.0, 5.0, 5.0]],  # Frame 2: wrapped (delta=-6.0 < -5.0, actually at 10.0)
            [[4.0, 5.0, 5.0]],  # Frame 3: moved right (delta=4.0, actually at 14.0)
            [[8.0, 5.0, 5.0]],  # Frame 4: moved right (delta=4.0, actually at 18.0)
        ], dtype=np.float64)

        box = np.array([[box_size, box_size, box_size]] * 5, dtype=np.float64)
        fragments = np.array([0])

        unwrapped = unwrap_system(trajectory, box, fragments)

        # Check that x-coordinates are monotonically increasing
        x_coords = unwrapped[:, 0, 0]
        assert np.all(np.diff(x_coords) > 0), \
            f"Unwrapped coordinates should increase monotonically, got {x_coords}"

    def test_multiple_fragments(self):
        """Test that different fragments can unwrap independently."""
        box_size = 10.0

        # Two separate molecules
        trajectory = np.array([
            # Frame 0
            [[2.0, 5.0, 5.0],  # Molecule 0 atom 0
             [6.0, 5.0, 5.0],  # Molecule 0 atom 1
             [7.0, 5.0, 5.0],  # Molecule 1 atom 0
             [8.0, 5.0, 5.0]], # Molecule 1 atom 1
            # Frame 1: Molecule 0 atom 1 crosses boundary, others don't
            [[2.5, 5.0, 5.0],  # Moved slightly right (delta=0.5)
             [0.0, 5.0, 5.0],  # Wrapped (delta=-6.0 < -5.0, actually at 10.0)
             [7.5, 5.0, 5.0],  # Didn't cross (delta=0.5)
             [8.5, 5.0, 5.0]], # Didn't cross (delta=0.5)
        ], dtype=np.float64)

        box = np.array([[box_size, box_size, box_size]] * 2, dtype=np.float64)
        fragments = np.array([0, 0, 1, 1])

        unwrapped = unwrap_system(trajectory, box, fragments)

        # Check molecule 0 atom 0 moved normally
        assert 2.0 < unwrapped[1, 0, 0] < 3.0, \
            f"Molecule 0 atom 0 should not need unwrapping, got {unwrapped[1, 0, 0]}"

        # Molecule 0 atom 1 should be unwrapped in frame 1
        assert unwrapped[1, 1, 0] >= box_size, \
            f"Molecule 0 atom 1 should be unwrapped (at ~10.0), got {unwrapped[1, 1, 0]}"

        # Molecule 1 should remain mostly unchanged
        assert unwrapped[1, 2, 0] < box_size, \
            "Molecule 1 should not be unwrapped"
        assert unwrapped[1, 3, 0] < box_size, \
            "Molecule 1 should not be unwrapped"

    def test_3d_unwrapping(self):
        """Test unwrapping in all three dimensions."""
        box_size = 10.0

        trajectory = np.array([
            [[5.0, 5.0, 5.0]],
            [[9.5, 9.5, 9.5]],  # Move near boundaries
            [[0.5, 0.5, 0.5]],  # Crossed boundaries in all dimensions (actually at ~10.5)
        ], dtype=np.float64)

        box = np.array([[box_size, box_size, box_size]] * 3, dtype=np.float64)
        fragments = np.array([0])

        unwrapped = unwrap_system(trajectory, box, fragments)

        # All dimensions of frame 2 should be unwrapped
        assert np.all(unwrapped[2, 0] > box_size), \
            f"All dimensions should be unwrapped, got {unwrapped[2, 0]}"

    def test_input_validation(self):
        """Test that invalid inputs raise appropriate errors."""
        trajectory = np.array([[[1.0, 1.0, 1.0]]], dtype=np.float64)
        box = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)
        fragments = np.array([0], dtype=np.uintp)

        # Wrong number of frames in box
        with pytest.raises(Exception):
            bad_box = np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]], dtype=np.float64)
            unwrap_system(trajectory, bad_box, fragments)

        # Invalid box dimensions shape
        with pytest.raises(Exception):
            bad_box = np.array([[10.0, 10.0]], dtype=np.float64)
            unwrap_system(trajectory, bad_box, fragments)

    def test_float32_support(self):
        """Test that float32 arrays are handled correctly."""
        trajectory = np.array([[
            [1.0, 1.0, 1.0],
            [1.5, 1.0, 1.0],
        ]], dtype=np.float32)

        box = np.array([[10.0, 10.0, 10.0]], dtype=np.float32)
        fragments = np.array([0, 0])

        unwrapped = unwrap_system(trajectory, box, fragments)

        assert unwrapped.dtype == np.float32, "Output dtype should match input dtype"
        assert np.allclose(unwrapped[0], trajectory[0]), \
            "Float32 coordinates should be handled correctly"

    def test_mixed_float32_and_float64_dtypes(self):
        """Test unwrapping across a boundary when trajectory and box have mixed f32/f64 dtypes."""
        frames = [
            [[9.0, 5.0, 5.0]],
            [[0.2, 5.0, 5.0]],
        ]
        boxes = [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]]
        expected_frame1 = np.array([[10.2, 5.0, 5.0]])

        unwrapped_f64 = unwrap_system(
            np.array(frames, dtype=np.float64),
            np.array(boxes, dtype=np.float32),
        )
        assert unwrapped_f64.dtype == np.float64
        np.testing.assert_allclose(unwrapped_f64[1], expected_frame1, atol=1e-5)

        unwrapped_f32 = unwrap_system(
            np.array(frames, dtype=np.float32),
            np.array(boxes, dtype=np.float64),
        )
        assert unwrapped_f32.dtype == np.float32
        np.testing.assert_allclose(unwrapped_f32[1], expected_frame1, atol=1e-5)

    def test_broken_frame0_made_whole_by_fragment_indices_across_int_dtypes(self):
        """Molecules split across PBC in frame 0 are assembled and tracked coherently."""
        trajectory = np.array([
            [[9.6, 5.0, 5.0], [0.4, 5.0, 5.0], [2.0, 5.0, 5.0]],
            [[0.2, 5.0, 5.0], [1.0, 5.0, 5.0], [2.3, 5.0, 5.0]],
        ], dtype=np.float64)
        boxes = np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]], dtype=np.float64)

        for fragments in [
            np.array([0, 0, 1], dtype=np.int64),
            np.array([0, 0, 1], dtype=np.int32),
            np.array([0, 0, 1], dtype=np.uintp),
            [0, 0, 1],
        ]:
            unwrapped = unwrap_system(trajectory, boxes, fragment_indices=fragments)
            np.testing.assert_allclose(
                unwrapped[0], [[9.6, 5.0, 5.0], [10.4, 5.0, 5.0], [2.0, 5.0, 5.0]], atol=1e-10
            )
            np.testing.assert_allclose(
                unwrapped[1], [[10.2, 5.0, 5.0], [11.0, 5.0, 5.0], [2.3, 5.0, 5.0]], atol=1e-10
            )

        with pytest.raises(ValueError, match="fragment_indices"):
            unwrap_system(trajectory, boxes, fragment_indices=[0, 0])

    def test_topology_bond_inference_makes_branched_molecule_whole(self, tmp_path):
        """unwrap_system(..., topology=topo) infers connected components from Topology bonds."""
        pointers = [0] * 28
        pointers[0] = 3   # NATOM
        pointers[1] = 1   # NTYPES
        pointers[3] = 2   # MBONA (bonds without H)
        pointers[11] = 1  # NRES
        pointers[12] = 2  # NBONA
        pointers[15] = 1  # NUMBND
        pointers_str = " ".join(str(x) for x in pointers)
        # Bond atom 0-1 (prmtop 3*idx: 0, 3, type 1) and atom 0-2 (0, 6, type 1)
        prmtop_text = f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG TITLE
%FORMAT(20a4)
branched_unwrap
%FLAG POINTERS
%FORMAT(10I8)
{pointers_str}
%FLAG ATOM_NAME
%FORMAT(20a4)
C0  C1  C2  
%FLAG CHARGE
%FORMAT(5E16.8)
  0.0  0.0  0.0
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
  1  1  1
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
MOL 
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
  1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  300.0
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  1.5
%FLAG BONDS_WITHOUT_HYDROGEN
%FORMAT(10I8)
  0  3  1  0  6  1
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
        prmtop_path = tmp_path / "branched.prmtop"
        prmtop_path.write_text(prmtop_text)
        topo = read_prmtop(str(prmtop_path))

        # True frame 0: C0 at 9.0, C1 at 6.0 (-3.0), C2 at 12.0 (+3.0, wrapped to 2.0) in 10 Å box.
        traj = np.array([[[9.0, 5.0, 5.0], [6.0, 5.0, 5.0], [2.0, 5.0, 5.0]]], dtype=np.float64)
        boxes = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)

        unwrapped = unwrap_system(traj, boxes, topology=topo)
        np.testing.assert_allclose(
            unwrapped[0], [[9.0, 5.0, 5.0], [6.0, 5.0, 5.0], [12.0, 5.0, 5.0]], atol=1e-10
        )

    def test_non_contiguous_and_float32_unwrap(self):
        """F-contiguous, strided, and float32 trajectories unwrap identically."""
        box = np.array([[10.0, 10.0, 10.0]] * 3, dtype=np.float64)
        traj_c = np.array([
            [[9.0, 5.0, 5.0], [9.5, 5.0, 5.0]],
            [[0.2, 5.0, 5.0], [0.7, 5.0, 5.0]],
            [[1.0, 5.0, 5.0], [1.5, 5.0, 5.0]],
        ], dtype=np.float64)
        frags = np.array([0, 0], dtype=np.int64)
        expected = unwrap_system(traj_c, box, frags)

        # F-contiguous
        traj_f = np.asfortranarray(traj_c)
        box_f = np.asfortranarray(box)
        np.testing.assert_allclose(unwrap_system(traj_f, box_f, frags), expected, atol=1e-12)

        # Strided view
        padded = np.zeros((6, 4, 3), dtype=np.float64)
        padded[::2, ::2, :] = traj_c
        np.testing.assert_allclose(unwrap_system(padded[::2, ::2, :], box, frags), expected, atol=1e-12)

        # float32 direct Rust path preserves float32 dtype
        traj_f32 = traj_c.astype(np.float32)
        box_f32 = box.astype(np.float32)
        out_f32 = unwrap_system(traj_f32, box_f32, frags)
        assert out_f32.dtype == np.float32
        np.testing.assert_allclose(out_f32, expected.astype(np.float32), atol=1e-5)

        # Non-contiguous float32
        traj_f32_f = np.asfortranarray(traj_f32)
        out_f32_f = unwrap_system(traj_f32_f, box_f32, frags)
        assert out_f32_f.dtype == np.float32
        np.testing.assert_allclose(out_f32_f, expected.astype(np.float32), atol=1e-5)

    def test_inplace_unwrap_and_validation(self):
        """inplace=True mutates C-contiguous float64 array and rejects non-contiguous/read-only/float32."""
        box = np.array([[10.0, 10.0, 10.0]] * 2, dtype=np.float64)
        traj = np.ascontiguousarray(np.array([
            [[9.0, 5.0, 5.0], [9.5, 5.0, 5.0]],
            [[0.2, 5.0, 5.0], [0.7, 5.0, 5.0]],
        ], dtype=np.float64))
        frags = np.array([0, 0], dtype=np.int64)
        expected = unwrap_system(traj.copy(), box, frags)

        returned = unwrap_system(traj, box, frags, inplace=True)
        assert returned is traj
        np.testing.assert_allclose(traj, expected, atol=1e-12)

        # Non-contiguous rejected
        with pytest.raises(ValueError, match="C-contiguous"):
            unwrap_system(np.asfortranarray(traj), box, frags, inplace=True)

        # Read-only rejected
        traj_ro = traj.copy()
        traj_ro.setflags(write=False)
        with pytest.raises(ValueError, match="C-contiguous writable float64"):
            unwrap_system(traj_ro, box, frags, inplace=True)

        # float32 rejected for inplace=True
        with pytest.raises(ValueError, match="C-contiguous writable float64"):
            unwrap_system(traj.astype(np.float32), box, frags, inplace=True)

    def test_invalid_shape_raises(self):
        """Trajectory or box with shape[-1] != 3 raises ValueError."""
        box = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)
        traj_bad = np.zeros((1, 2, 4), dtype=np.float64)
        with pytest.raises(ValueError):
            unwrap_system(traj_bad, box)
        with pytest.raises(ValueError):
            unwrap_system(traj_bad.astype(np.float32), box)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
