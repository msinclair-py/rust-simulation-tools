"""Tests for MM-PBSA binding free energy calculations."""

import numpy as np
import pytest
from pathlib import Path

from rust_simulation_tools import (
    read_prmtop,
    read_inpcrd,
    GbModel,
    GbParams,
    PbParams,
    NonpolarModel,
    SaParams,
    DcdReader,
    compute_mm_energy,
    compute_gb_energy,
    compute_sa_energy,
    compute_pb_energy,
    compute_binding_energy,
    compute_binding_energy_single_frame,
    compute_binding_energy_three_trajectory,
    compute_alanine_scan,
    compute_alanine_scan_single_frame,
    decompose_binding_energy,
    interaction_entropy,
    quasi_harmonic_entropy,
    extract_subtopology,
)


DATA_DIR = Path(__file__).parent.parent / "data"
SOLVATED_PEPTIDE_PRMTOP = (
    Path(__file__).parent.parent
    / "crates"
    / "tleap"
    / "tests"
    / "fixtures"
    / "solvated_peptide"
    / "reference.prmtop"
)
# Number of residues to extract for fast tests
N_TEST_RESIDUES = 20


@pytest.fixture
def full_topology():
    """Load the full AMBER topology."""
    path = DATA_DIR / "amber.prmtop"
    if not path.exists():
        pytest.skip("amber.prmtop not found in data directory")
    return read_prmtop(str(path))


@pytest.fixture
def dcd_path():
    """Path to the full DCD trajectory (matches amber.prmtop)."""
    path = DATA_DIR / "amber.dcd"
    if not path.exists():
        pytest.skip("amber.dcd not found in data directory")
    return str(path)


@pytest.fixture
def first_frame_angstrom(full_topology, dcd_path):
    """First frame coordinates in Angstroms (returned directly by DcdReader)."""
    reader = DcdReader(dcd_path)
    frame, _box = reader.read_frame()
    return frame


@pytest.fixture
def sub_topology(full_topology):
    """Extract a small sub-topology (first N_TEST_RESIDUES residues) for fast tests."""
    ptrs = np.array(full_topology.residue_pointers())
    end_atom = int(ptrs[N_TEST_RESIDUES])
    atom_indices = list(range(end_atom))
    return extract_subtopology(full_topology, atom_indices), atom_indices


@pytest.fixture
def sub_coords(first_frame_angstrom, sub_topology):
    """Coordinates for the sub-topology atoms in Angstroms."""
    _sub_topo, atom_indices = sub_topology
    return first_frame_angstrom[atom_indices]


@pytest.fixture
def sub_topo(sub_topology):
    """Just the sub-topology object."""
    return sub_topology[0]


@pytest.fixture
def residue_split():
    """Split the test residues into two non-covalently-linked segments (omitting linker residue mid - 1)."""
    mid = N_TEST_RESIDUES // 2
    return list(range(0, mid - 1)), list(range(mid, N_TEST_RESIDUES))


class TestMmEnergy:
    """Tests for molecular mechanics energy calculations."""

    def test_compute_mm_energy(self, sub_topo, sub_coords):
        """MM energy returns valid result with all components."""
        mm = compute_mm_energy(sub_topo, sub_coords)

        assert mm is not None
        assert isinstance(mm.bond, float)
        assert isinstance(mm.angle, float)
        assert isinstance(mm.dihedral, float)
        assert isinstance(mm.cmap, float)
        assert isinstance(mm.vdw, float)
        assert isinstance(mm.elec, float)
        assert isinstance(mm.vdw_14, float)
        assert isinstance(mm.elec_14, float)

    def test_mm_energy_total(self, sub_topo, sub_coords):
        """Total MM energy equals the sum of components."""
        mm = compute_mm_energy(sub_topo, sub_coords)

        expected_total = (
            mm.bond + mm.angle + mm.dihedral + mm.cmap
            + mm.vdw + mm.elec + mm.vdw_14 + mm.elec_14
        )
        assert abs(mm.total() - expected_total) < 1e-6

    def test_mm_energy_bond_nonnegative(self, sub_topo, sub_coords):
        """Bond energy should be non-negative (harmonic potential)."""
        mm = compute_mm_energy(sub_topo, sub_coords)
        assert mm.bond >= 0.0

    def test_mm_energy_angle_nonnegative(self, sub_topo, sub_coords):
        """Angle energy should be non-negative (harmonic potential)."""
        mm = compute_mm_energy(sub_topo, sub_coords)
        assert mm.angle >= 0.0

    def test_mm_energy_reasonable_magnitude(self, sub_topo, sub_coords):
        """MM energy components should be in a physically reasonable range."""
        mm = compute_mm_energy(sub_topo, sub_coords)
        # For a small protein fragment, individual terms should not be astronomical
        for component in [mm.bond, mm.angle, mm.dihedral, mm.vdw, mm.elec]:
            assert np.isfinite(component)
            assert abs(component) < 1e8


class TestGbEnergy:
    """Tests for Generalized Born solvation energy."""

    def test_compute_gb_energy_default(self, sub_topo, sub_coords):
        """GB energy with default parameters returns valid result."""
        gb = compute_gb_energy(sub_topo, sub_coords)

        assert gb is not None
        assert isinstance(gb.total, float)
        assert gb.total < 0.0, "GB solvation energy should be negative"

    def test_compute_gb_energy_obc2(self, sub_topo, sub_coords):
        """GB energy with OBC-II model."""
        params = GbParams(model=GbModel.ObcII, salt_concentration=0.15)
        gb = compute_gb_energy(sub_topo, sub_coords, params)

        assert gb.total < 0.0

    def test_gb_born_radii(self, sub_topo, sub_coords):
        """Born radii array has correct length and positive values."""
        gb = compute_gb_energy(sub_topo, sub_coords)
        radii = np.array(gb.born_radii())

        assert len(radii) == sub_topo.n_atoms
        assert np.all(radii > 0.0), "Born radii should be positive"

    @pytest.mark.parametrize(
        "model", [GbModel.Hct, GbModel.ObcI, GbModel.ObcII, GbModel.GbNeck2]
    )
    def test_gb_all_models(self, sub_topo, sub_coords, model):
        """All GB models produce finite negative solvation energy."""
        params = GbParams(model=model)
        gb = compute_gb_energy(sub_topo, sub_coords, params)

        assert np.isfinite(gb.total)
        assert gb.total < 0.0


class TestSaEnergy:
    """Tests for surface area (non-polar solvation) energy."""

    def test_compute_sa_energy_default(self, sub_topo, sub_coords):
        """SA energy with default parameters."""
        sa = compute_sa_energy(sub_topo, sub_coords)

        assert sa is not None
        assert isinstance(sa.total, float)
        assert sa.total_sasa > 0.0, "Total SASA should be positive"

    def test_compute_sa_energy_custom(self, sub_topo, sub_coords):
        """SA energy with custom surface tension and probe radius."""
        params = SaParams(probe_radius=1.4, surface_tension=0.0072)
        sa = compute_sa_energy(sub_topo, sub_coords, params)

        assert sa.total_sasa > 0.0
        assert np.isfinite(sa.total)

    def test_sa_per_atom_sasa(self, sub_topo, sub_coords):
        """Per-atom SASA array has correct length and non-negative values."""
        sa = compute_sa_energy(sub_topo, sub_coords)
        per_atom = np.array(sa.per_atom_sasa())

        assert len(per_atom) == sub_topo.n_atoms
        assert np.all(per_atom >= 0.0), "Per-atom SASA should be non-negative"

    def test_sa_total_is_sum_of_per_atom(self, sub_topo, sub_coords):
        """Total SASA should equal sum of per-atom SASA values."""
        sa = compute_sa_energy(sub_topo, sub_coords)
        per_atom = np.array(sa.per_atom_sasa())

        np.testing.assert_allclose(sa.total_sasa, per_atom.sum(), rtol=1e-5)


class TestBindingEnergySingleFrame:
    """Tests for single-frame binding free energy."""

    def test_single_frame_binding(self, sub_topo, sub_coords, residue_split):
        """Single-frame binding energy produces valid delta values."""
        receptor_res, ligand_res = residue_split

        frame = compute_binding_energy_single_frame(
            sub_topo, sub_coords,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
        )

        assert frame is not None
        assert np.isfinite(frame.delta_mm)
        assert np.isfinite(frame.delta_gb)
        assert np.isfinite(frame.delta_sa)
        assert np.isfinite(frame.delta_total)

    def test_single_frame_delta_decomposition(self, sub_topo, sub_coords, residue_split):
        """Delta total should equal sum of delta components."""
        receptor_res, ligand_res = residue_split

        frame = compute_binding_energy_single_frame(
            sub_topo, sub_coords,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
        )

        expected = frame.delta_mm + frame.delta_gb + frame.delta_sa
        assert abs(frame.delta_total - expected) < 1e-4

    def test_single_frame_with_params(self, sub_topo, sub_coords, residue_split):
        """Single-frame binding with explicit GB/SA parameters."""
        receptor_res, ligand_res = residue_split

        frame = compute_binding_energy_single_frame(
            sub_topo, sub_coords,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
            gb_params=GbParams(model=GbModel.ObcII, salt_concentration=0.15),
            sa_params=SaParams(probe_radius=1.4, surface_tension=0.0072),
        )

        assert np.isfinite(frame.delta_total)

    def test_single_frame_subsystem_energies(self, sub_topo, sub_coords, residue_split):
        """Complex, receptor, and ligand energies are all finite."""
        receptor_res, ligand_res = residue_split

        frame = compute_binding_energy_single_frame(
            sub_topo, sub_coords,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
        )

        for attr in [
            "complex_mm", "complex_gb", "complex_sa", "complex_total",
            "receptor_mm", "receptor_gb", "receptor_sa", "receptor_total",
            "ligand_mm", "ligand_gb", "ligand_sa", "ligand_total",
        ]:
            assert np.isfinite(getattr(frame, attr)), f"{attr} is not finite"

    def test_delta_is_complex_minus_parts(self, sub_topo, sub_coords, residue_split):
        """Delta = complex - receptor - ligand for each component."""
        receptor_res, ligand_res = residue_split

        f = compute_binding_energy_single_frame(
            sub_topo, sub_coords,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
        )

        np.testing.assert_allclose(f.delta_mm, f.complex_mm - f.receptor_mm - f.ligand_mm, atol=1e-4)
        np.testing.assert_allclose(f.delta_gb, f.complex_gb - f.receptor_gb - f.ligand_gb, atol=1e-4)
        np.testing.assert_allclose(f.delta_sa, f.complex_sa - f.receptor_sa - f.ligand_sa, atol=1e-4)
        np.testing.assert_allclose(
            f.delta_total, f.complex_total - f.receptor_total - f.ligand_total, atol=1e-4
        )


class TestDecomposition:
    """Tests for per-residue energy decomposition."""

    def test_decompose_binding(self, sub_topo, sub_coords, residue_split):
        """Decomposition produces correct number of residue contributions."""
        receptor_res, ligand_res = residue_split

        decomp = decompose_binding_energy(
            sub_topo, sub_coords,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
        )

        assert decomp is not None
        assert len(decomp.receptor_residues) == len(receptor_res)
        assert len(decomp.ligand_residues) == len(ligand_res)

    def test_residue_contribution_fields(self, sub_topo, sub_coords, residue_split):
        """Each residue contribution has expected fields and total = sum of parts."""
        receptor_res, ligand_res = residue_split

        decomp = decompose_binding_energy(
            sub_topo, sub_coords,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
        )

        for res in decomp.receptor_residues:
            assert isinstance(res.residue_index, int)
            assert isinstance(res.residue_label, str)
            assert len(res.residue_label) > 0
            assert np.isfinite(res.vdw)
            assert np.isfinite(res.elec)
            assert np.isfinite(res.gb)
            assert np.isfinite(res.sa)
            expected_total = res.vdw + res.elec + res.gb + res.sa
            assert abs(res.total() - expected_total) < 1e-6


class TestTrajectoryBinding:
    """Tests for multi-frame trajectory binding energy on solvated inputs."""

    @pytest.mark.slow
    def test_trajectory_binding_dcd(self, full_topology, dcd_path):
        """Trajectory binding energy strips solvent/ions from broad residue ranges."""
        # Chain 0 is residues 0..1365; chain 1 (binder) starts at residue 1365.
        chain_break = 1365
        receptor_res = list(range(0, chain_break))
        ligand_res = list(range(chain_break, full_topology.n_residues))

        result = compute_binding_energy(
            full_topology,
            trajectory_path=dcd_path,
            receptor_residues=receptor_res,
            ligand_residues=ligand_res,
            trajectory_format="dcd",
            stride=500,  # large stride to only process a few frames
        )

        assert result is not None
        assert len(result.frames) > 0
        assert np.isfinite(result.mean_delta_total)
        assert np.isfinite(result.std_delta_total)
        assert result.sem_delta_total >= 0.0

    @pytest.mark.slow
    def test_trajectory_last_frame_coords(self, full_topology, dcd_path):
        """Last frame coordinates have the stripped complex shape."""
        solute = full_topology.select("protein")
        chain_break = 1365

        result = compute_binding_energy(
            full_topology,
            trajectory_path=dcd_path,
            receptor_residues=list(range(0, chain_break)),
            ligand_residues=list(range(chain_break, full_topology.n_residues)),
            trajectory_format="dcd",
            stride=500,
        )

        last_coords = result.last_frame_coords()
        assert last_coords.shape == (solute.n_atoms, 3)


class TestEntropy:
    """Tests for entropy estimation methods."""

    def test_quasi_harmonic_entropy(self, sub_topo, sub_coords):
        """Quasi-harmonic entropy from a synthetic multi-frame trajectory."""
        n_atoms = sub_topo.n_atoms
        n_frames = 50
        # Create a synthetic trajectory with small perturbations
        rng = np.random.default_rng(42)
        traj = np.stack([sub_coords + rng.normal(0, 0.1, sub_coords.shape) for _ in range(n_frames)])

        masses = np.ones(n_atoms) * 12.0

        qh = quasi_harmonic_entropy(traj, masses, temperature=298.15)
        if qh is not None:
            assert np.isfinite(qh.minus_tds)
            assert qh.method == "quasi_harmonic"


class TestSubtopology:
    """Tests for sub-topology extraction."""

    def test_extract_subtopology(self, full_topology):
        """Extracting a subset of atoms produces a valid topology."""
        n_subset = min(100, full_topology.n_atoms)
        atom_indices = list(range(n_subset))
        sub = extract_subtopology(full_topology, atom_indices)

        assert sub.n_atoms == n_subset
        assert sub.n_residues > 0
        assert sub.n_residues <= full_topology.n_residues

    def test_subtopology_consistency(self, sub_topo):
        """Sub-topology has consistent internal data."""
        assert sub_topo.n_atoms > 0
        assert sub_topo.n_residues == N_TEST_RESIDUES
        assert len(sub_topo.atom_names) == sub_topo.n_atoms
        assert len(sub_topo.residue_labels) == sub_topo.n_residues
        charges = np.array(sub_topo.charges())
        assert len(charges) == sub_topo.n_atoms

    def test_subtopology_energy(self, sub_topo, sub_coords):
        """MM energy can be computed on an extracted sub-topology."""
        mm = compute_mm_energy(sub_topo, sub_coords)
        assert np.isfinite(mm.total())


class TestSolvatedTopology:
    """Tests that MM-PBSA works transparently with solvated topologies."""

    def test_solvated_matches_stripped(self, full_topology, first_frame_angstrom):
        """Binding energy from solvated topology matches stripped-topology result.

        Passes the full solvated topology + receptor/ligand residue indices and
        verifies the result matches computing on a pre-stripped complex sub-topology.
        """
        # Use two non-covalently-linked segments (omitting residue mid - 1).
        mid = N_TEST_RESIDUES // 2
        receptor_res_orig = list(range(0, mid - 1))
        ligand_res_orig = list(range(mid, N_TEST_RESIDUES))

        # --- Stripped path: manually extract complex sub-topology first ---
        complex_res = receptor_res_orig + ligand_res_orig
        complex_sel = full_topology.build_selection(complex_res)
        complex_atom_indices = list(int(x) for x in complex_sel["atom_indices"])
        stripped_top = extract_subtopology(full_topology, complex_atom_indices)
        stripped_coords = first_frame_angstrom[complex_atom_indices]

        n_rec = len(receptor_res_orig)
        stripped_receptor_res = list(range(0, n_rec))
        stripped_ligand_res = list(range(n_rec, len(complex_res)))

        frame_stripped = compute_binding_energy_single_frame(
            stripped_top, stripped_coords,
            receptor_residues=stripped_receptor_res,
            ligand_residues=stripped_ligand_res,
        )

        # --- Solvated path: pass solvated topology directly ---
        frame_solvated = compute_binding_energy_single_frame(
            full_topology, first_frame_angstrom,
            receptor_residues=receptor_res_orig,
            ligand_residues=ligand_res_orig,
        )

        # Results should match exactly (same atoms, same computation).
        np.testing.assert_allclose(frame_solvated.delta_total, frame_stripped.delta_total, atol=1e-4)
        np.testing.assert_allclose(frame_solvated.delta_mm, frame_stripped.delta_mm, atol=1e-4)
        np.testing.assert_allclose(frame_solvated.delta_gb, frame_stripped.delta_gb, atol=1e-4)
        np.testing.assert_allclose(frame_solvated.delta_sa, frame_stripped.delta_sa, atol=1e-4)

    def test_broad_ranges_strip_water_and_mobile_ions(self):
        """Ranges spanning water and Na+/Cl- match solute-only binding and decomposition."""
        topo = read_prmtop(str(SOLVATED_PEPTIDE_PRMTOP))
        # Deterministic well-separated coordinates in Angstroms (avoids atom clashes).
        idx = np.arange(topo.n_atoms, dtype=np.float64)
        coords = np.column_stack([
            (idx % 14) * 3.5,
            ((idx // 14) % 14) * 3.5,
            (idx // 196) * 3.5,
        ])

        expected_frame = compute_binding_energy_single_frame(
            topo,
            coords,
            receptor_residues=[0, 1, 2],
            ligand_residues=[4, 5, 6, 7],
        )
        got_frame = compute_binding_energy_single_frame(
            topo,
            coords,
            receptor_residues=[0, 1, 2, 8, 12],
            ligand_residues=list(range(4, topo.n_residues)),
        )
        np.testing.assert_allclose(got_frame.delta_total, expected_frame.delta_total, atol=1e-8)
        np.testing.assert_allclose(got_frame.delta_mm, expected_frame.delta_mm, atol=1e-8)
        np.testing.assert_allclose(got_frame.delta_gb, expected_frame.delta_gb, atol=1e-8)
        np.testing.assert_allclose(got_frame.delta_sa, expected_frame.delta_sa, atol=1e-8)

        expected_decomp = decompose_binding_energy(
            topo,
            coords,
            receptor_residues=[0, 1, 2],
            ligand_residues=[4, 5, 6, 7],
        )
        got_decomp = decompose_binding_energy(
            topo,
            coords,
            receptor_residues=[0, 1, 2, 8, 12],
            ligand_residues=list(range(4, topo.n_residues)),
        )
        assert [r.residue_index for r in got_decomp.receptor_residues] == [0, 1, 2]
        assert [r.residue_index for r in got_decomp.ligand_residues] == [4, 5, 6, 7]
        np.testing.assert_allclose(
            [r.total() for r in got_decomp.ligand_residues],
            [r.total() for r in expected_decomp.ligand_residues],
            atol=1e-8,
        )

    def test_empty_after_solvent_strip_raises_value_error(self):
        """Passing only water/mobile-ion residues raises ValueError."""
        topo = read_prmtop(str(SOLVATED_PEPTIDE_PRMTOP))
        coords = np.zeros((topo.n_atoms, 3), dtype=np.float64)
        coords[:, 0] = np.arange(topo.n_atoms, dtype=np.float64) * 3.0

        with pytest.raises(ValueError, match="ligand"):
            compute_binding_energy_single_frame(
                topo,
                coords,
                receptor_residues=list(range(0, 8)),
                ligand_residues=list(range(8, topo.n_residues)),
            )

        with pytest.raises(ValueError, match="ligand"):
            decompose_binding_energy(
                topo,
                coords,
                receptor_residues=list(range(0, 8)),
                ligand_residues=list(range(8, topo.n_residues)),
            )


class TestGbParamsConfig:
    """Tests for GB parameter configuration."""

    def test_default_params(self, sub_topo, sub_coords):
        """Default GbParams produce valid energy."""
        params = GbParams()
        gb = compute_gb_energy(sub_topo, sub_coords, params)
        assert np.isfinite(gb.total)

    def test_salt_concentration(self, sub_topo, sub_coords):
        """Different salt concentrations produce different energies."""
        gb_0 = compute_gb_energy(sub_topo, sub_coords, GbParams(salt_concentration=0.0))
        gb_1 = compute_gb_energy(sub_topo, sub_coords, GbParams(salt_concentration=0.15))

        assert gb_0.total != gb_1.total

    def test_different_models_different_energies(self, sub_topo, sub_coords):
        """Different GB models produce different solvation energies."""
        gb_hct = compute_gb_energy(sub_topo, sub_coords, GbParams(model=GbModel.Hct))
        gb_obc2 = compute_gb_energy(sub_topo, sub_coords, GbParams(model=GbModel.ObcII))

        assert gb_hct.total != gb_obc2.total


class TestSaParamsConfig:
    """Tests for SA parameter configuration."""

    def test_default_params(self, sub_topo, sub_coords):
        """Default SaParams produce valid energy."""
        params = SaParams()
        sa = compute_sa_energy(sub_topo, sub_coords, params)
        assert np.isfinite(sa.total)
        assert sa.total_sasa > 0.0

    def test_different_surface_tension(self, sub_topo, sub_coords):
        """Different surface tension values produce proportionally different energies."""
        sa_low = compute_sa_energy(sub_topo, sub_coords, SaParams(surface_tension=0.005))
        sa_high = compute_sa_energy(sub_topo, sub_coords, SaParams(surface_tension=0.01))

        # Same SASA, different gamma
        assert sa_low.total != sa_high.total
        assert abs(sa_high.total) > abs(sa_low.total)

    def test_different_probe_radius(self, sub_topo, sub_coords):
        """Different probe radii produce different SASA values."""
        sa_small = compute_sa_energy(sub_topo, sub_coords, SaParams(probe_radius=1.0))
        sa_large = compute_sa_energy(sub_topo, sub_coords, SaParams(probe_radius=2.0))

        assert sa_large.total_sasa != sa_small.total_sasa


class TestSubsetSelectionsAndCovalentCuts:
    """Tests for subset/Selection support, interleaved subset errors, and covalent cut guards."""

    def test_extract_subtopology_rejects_interleaved_residue_atoms(self):
        topo = read_prmtop(str(SOLVATED_PEPTIDE_PRMTOP))
        res0 = list(topo.get_atom_indices([0]))
        res1 = list(topo.get_atom_indices([1]))
        interleaved = [int(res0[0]), int(res1[0]), int(res0[1])]
        with pytest.raises(ValueError, match="contiguous"):
            extract_subtopology(topo, interleaved)

    def test_single_subsystem_evaluators_accept_selection_expr_and_interleaved_atoms(self):
        topo = read_prmtop(str(SOLVATED_PEPTIDE_PRMTOP))
        idx = np.arange(topo.n_atoms, dtype=np.float64)
        coords = np.column_stack([
            (idx % 14) * 3.5,
            ((idx // 14) % 14) * 3.5,
            (idx // 196) * 3.5,
        ])

        target_res = [2, 3]
        atom_idx = [int(x) for x in topo.get_atom_indices(target_res)]
        manual_top = extract_subtopology(topo, atom_idx)
        manual_coords = coords[atom_idx]

        exp_mm = compute_mm_energy(manual_top, manual_coords).total()
        exp_gb = compute_gb_energy(manual_top, manual_coords).total
        exp_sa = compute_sa_energy(manual_top, manual_coords).total
        from rust_simulation_tools import PbParams
        pb_params = PbParams(grid_spacing=1.5, grid_buffer=6.0, fillratio=0.0)
        exp_pb = compute_pb_energy(manual_top, manual_coords, pb_params).total

        sel_obj = topo.select("resid 3-4")
        # Reverse atom list interleaves/permutes across residues 3 and 2; canonical resolver aligns both!
        reversed_atoms = list(reversed(atom_idx))

        # Excising residues [2, 3] out of peptide chain 0..8 severs 2 covalent bonds -> emits RuntimeWarning!
        for kwargs in [
            {"selection": sel_obj},
            {"selection": "resid 3-4"},
            {"selection": reversed_atoms},
            {"residue_indices": target_res},
        ]:
            with pytest.warns(RuntimeWarning, match="subset selection severs"):
                assert compute_mm_energy(topo, coords, **kwargs).total() == pytest.approx(exp_mm, abs=1e-8)
            with pytest.warns(RuntimeWarning, match="subset selection severs"):
                assert compute_gb_energy(topo, coords, **kwargs).total == pytest.approx(exp_gb, abs=1e-8)
            with pytest.warns(RuntimeWarning, match="subset selection severs"):
                assert compute_sa_energy(topo, coords, **kwargs).total == pytest.approx(exp_sa, abs=1e-8)
            with pytest.warns(RuntimeWarning, match="subset selection severs"):
                assert compute_pb_energy(topo, coords, pb_params, **kwargs).total == pytest.approx(
                    exp_pb, abs=1e-8
                )

    def test_binding_and_decomposition_with_selections_residue_preservation_and_covalent_cuts(self):
        topo = read_prmtop(str(SOLVATED_PEPTIDE_PRMTOP))
        idx = np.arange(topo.n_atoms, dtype=np.float64)
        coords = np.column_stack([
            (idx % 14) * 3.5,
            ((idx // 14) % 14) * 3.5,
            (idx // 196) * 3.5,
        ])

        # Residues 0..8 are covalently bonded peptide residues!
        # Direct covalent bond between [1, 2] and [3, 4] is rejected unless allow_covalent_cuts=True.
        rec_sel = topo.select("resid 2-3")  # 0-based residues [1, 2]
        lig_sel = topo.select("resid 4-5")  # 0-based residues [3, 4]

        with pytest.raises(ValueError, match="covalent"):
            compute_binding_energy_single_frame(topo, coords, rec_sel, lig_sel)

        with pytest.raises(ValueError, match="covalent"):
            decompose_binding_energy(topo, coords, rec_sel, lig_sel)

        with pytest.warns(RuntimeWarning, match="covalent"):
            frame = compute_binding_energy_single_frame(
                topo, coords, receptor_selection=rec_sel, ligand_selection="resid 4-5", allow_covalent_cuts=True
            )
        with pytest.warns(RuntimeWarning, match="covalent"):
            expected_frame = compute_binding_energy_single_frame(
                topo, coords, receptor_residues=[1, 2], ligand_residues=[3, 4], allow_covalent_cuts=True
            )
        assert frame.delta_total == pytest.approx(expected_frame.delta_total, abs=1e-8)

        with pytest.warns(RuntimeWarning, match="covalent"):
            decomp = decompose_binding_energy(
                topo, coords, receptor_selection=rec_sel, ligand_selection=lig_sel, allow_covalent_cuts=True
            )
        # Original 0-based Topology residue indices [1, 2] and [3, 4] are preserved (NOT remapped to 0..4)!
        assert [r.residue_index for r in decomp.receptor_residues] == [1, 2]
        assert [r.residue_index for r in decomp.ligand_residues] == [3, 4]

        # Pocket excision: non-adjacent residues [1] vs [5] have covalent cuts to [0, 2] and [4, 6],
        # NOT to each other, so allow_covalent_cuts=False succeeds and emits a RuntimeWarning!
        with pytest.warns(RuntimeWarning, match="excising subset severs"):
            excised = compute_binding_energy_single_frame(
                topo, coords, receptor_selection="resid 2", ligand_selection="resid 6"
            )
        assert np.isfinite(excised.delta_total)

        with pytest.warns(RuntimeWarning, match="excising subset severs"):
            excised_decomp = decompose_binding_energy(
                topo, coords, receptor_selection="resid 2", ligand_selection="resid 6"
            )
        assert [r.residue_index for r in excised_decomp.receptor_residues] == [1]
        assert [r.residue_index for r in excised_decomp.ligand_residues] == [5]


class TestParamGetters:
    """Every GbParams and PbParams constructor parameter exposes a read-only getter."""

    def test_gb_params_defaults_custom_and_read_only(self):
        default = GbParams()
        assert default.model == GbModel.ObcI
        assert default.solute_dielectric == pytest.approx(1.0)
        assert default.solvent_dielectric == pytest.approx(78.3)
        assert default.salt_concentration == pytest.approx(0.15)
        assert default.temperature == pytest.approx(300.0)
        assert default.offset == pytest.approx(0.09)
        assert default.rgbmax == pytest.approx(25.0)
        assert default.cutoff == pytest.approx(9999.0)

        custom = GbParams(
            model=GbModel.ObcII,
            solute_dielectric=2.0,
            solvent_dielectric=80.0,
            salt_concentration=0.1,
            temperature=310.0,
            offset=0.13,
            rgbmax=30.0,
            cutoff=16.0,
        )
        assert custom.model == GbModel.ObcII
        assert custom.solute_dielectric == pytest.approx(2.0)
        assert custom.solvent_dielectric == pytest.approx(80.0)
        assert custom.salt_concentration == pytest.approx(0.1)
        assert custom.temperature == pytest.approx(310.0)
        assert custom.offset == pytest.approx(0.13)
        assert custom.rgbmax == pytest.approx(30.0)
        assert custom.cutoff == pytest.approx(16.0)

        for attr, val in [
            ("model", GbModel.Hct),
            ("solute_dielectric", 4.0),
            ("solvent_dielectric", 78.5),
            ("salt_concentration", 0.2),
            ("temperature", 298.15),
            ("offset", 0.1),
            ("rgbmax", 20.0),
            ("cutoff", 12.0),
        ]:
            with pytest.raises(AttributeError):
                setattr(custom, attr, val)

    def test_pb_params_defaults_custom_and_read_only(self):
        default = PbParams()
        assert default.grid_spacing == pytest.approx(0.5)
        assert default.grid_buffer == pytest.approx(10.0)
        assert default.solute_dielectric == pytest.approx(1.0)
        assert default.solvent_dielectric == pytest.approx(80.0)
        assert default.salt_concentration == pytest.approx(0.15)
        assert default.temperature == pytest.approx(300.0)
        assert default.probe_radius == pytest.approx(1.4)
        assert default.ion_radius == pytest.approx(2.0)
        assert default.tolerance == pytest.approx(1e-6)
        assert default.max_iterations == 10000
        assert default.fillratio == pytest.approx(4.0)
        assert default.fscale == 8

        custom = PbParams(
            grid_spacing=0.75,
            grid_buffer=12.0,
            solute_dielectric=2.0,
            solvent_dielectric=78.5,
            salt_concentration=0.1,
            temperature=310.0,
            probe_radius=1.5,
            ion_radius=2.5,
            tolerance=1e-5,
            max_iterations=5000,
            fillratio=3.0,
            fscale=4,
        )
        assert custom.grid_spacing == pytest.approx(0.75)
        assert custom.grid_buffer == pytest.approx(12.0)
        assert custom.solute_dielectric == pytest.approx(2.0)
        assert custom.solvent_dielectric == pytest.approx(78.5)
        assert custom.salt_concentration == pytest.approx(0.1)
        assert custom.temperature == pytest.approx(310.0)
        assert custom.probe_radius == pytest.approx(1.5)
        assert custom.ion_radius == pytest.approx(2.5)
        assert custom.tolerance == pytest.approx(1e-5)
        assert custom.max_iterations == 5000
        assert custom.fillratio == pytest.approx(3.0)
        assert custom.fscale == 4

        for attr, val in [
            ("grid_spacing", 1.0),
            ("grid_buffer", 8.0),
            ("solute_dielectric", 1.0),
            ("solvent_dielectric", 80.0),
            ("salt_concentration", 0.0),
            ("temperature", 298.15),
            ("probe_radius", 1.4),
            ("ion_radius", 2.0),
            ("tolerance", 1e-4),
            ("max_iterations", 1000),
            ("fillratio", 2.0),
            ("fscale", 2),
        ]:
            with pytest.raises(AttributeError):
                setattr(custom, attr, val)


PROTEIN_PROTEIN_DIR = (
    Path(__file__).parent.parent
    / "crates"
    / "mmpbsa"
    / "tests"
    / "fixtures"
    / "complexes"
    / "protein_protein"
)


def _write_mdcrd(path: Path, frames: list[np.ndarray]) -> None:
    lines = ["synthetic mdcrd\n"]
    for frame in frames:
        flat = np.asarray(frame, dtype=np.float64).ravel()
        chunks = [f"{v:8.3f}" for v in flat]
        for i in range(0, len(chunks), 10):
            lines.append("".join(chunks[i : i + 10]) + "\n")
    path.write_text("".join(lines))


class TestMmpbsaWorkflows115:
    """Smoke tests for 3-trajectory binding, PB decomposition, alanine scanning, and inp=2."""

    def test_three_trajectory_binding_differing_frames_and_variance(self, tmp_path):
        com_top = read_prmtop(str(PROTEIN_PROTEIN_DIR / "complex.prmtop"))
        rec_top = read_prmtop(str(PROTEIN_PROTEIN_DIR / "receptor.prmtop"))
        lig_top = read_prmtop(str(PROTEIN_PROTEIN_DIR / "ligand.prmtop"))
        coords, _ = read_inpcrd(str(PROTEIN_PROTEIN_DIR / "complex.inpcrd"))

        n_rec = rec_top.n_atoms
        com_frames = [coords, coords + 0.01, coords - 0.01]
        rec_frames = [coords[:n_rec], coords[:n_rec] + 0.02]
        lig_frames = [coords[n_rec:], coords[n_rec:] + 0.03, coords[n_rec:] - 0.02, coords[n_rec:] + 0.01]

        com_traj = tmp_path / "com.mdcrd"
        rec_traj = tmp_path / "rec.mdcrd"
        lig_traj = tmp_path / "lig.mdcrd"
        _write_mdcrd(com_traj, com_frames)
        _write_mdcrd(rec_traj, rec_frames)
        _write_mdcrd(lig_traj, lig_frames)

        res = compute_binding_energy_three_trajectory(
            com_top,
            str(com_traj),
            rec_top,
            str(rec_traj),
            lig_top,
            str(lig_traj),
        )
        assert len(res.complex.frames) == 3
        assert len(res.receptor.frames) == 2
        assert len(res.ligand.frames) == 4
        assert res.mean_delta_total == pytest.approx(
            res.complex.mean_total - res.receptor.mean_total - res.ligand.mean_total,
            abs=1e-10,
        )
        expected_std = np.sqrt(
            res.complex.std_total**2 + res.receptor.std_total**2 + res.ligand.std_total**2
        )
        assert res.std_delta_total == pytest.approx(expected_std, abs=1e-10)
        expected_sem = np.sqrt(
            res.complex.sem_total**2 + res.receptor.sem_total**2 + res.ligand.sem_total**2
        )
        assert res.sem_delta_total == pytest.approx(expected_sem, abs=1e-10)

    def test_pb_per_residue_decomposition(self):
        top = read_prmtop(str(PROTEIN_PROTEIN_DIR / "complex.prmtop"))
        coords, _ = read_inpcrd(str(PROTEIN_PROTEIN_DIR / "complex.inpcrd"))
        rec_res = list(range(0, 7))
        lig_res = list(range(7, top.n_residues))
        pb = PbParams(grid_spacing=1.0, grid_buffer=6.0, fillratio=0.0, tolerance=1e-5)

        frame = compute_binding_energy_single_frame(
            top, coords, receptor_residues=rec_res, ligand_residues=lig_res, pb_params=pb
        )
        decomp = decompose_binding_energy(
            top, coords, receptor_residues=rec_res, ligand_residues=lig_res, pb_params=pb
        )
        all_res = [*decomp.receptor_residues, *decomp.ligand_residues]
        assert len(decomp.receptor_residues) == 7
        assert len(decomp.ligand_residues) == top.n_residues - 7
        assert sum(r.polar for r in all_res) == pytest.approx(frame.delta_polar, abs=1e-8)
        assert sum(r.total() for r in all_res) == pytest.approx(frame.delta_total, abs=1e-8)

    def test_alanine_scanning_single_frame_trajectory_and_rejections(self, tmp_path):
        top = read_prmtop(str(PROTEIN_PROTEIN_DIR / "complex.prmtop"))
        coords, _ = read_inpcrd(str(PROTEIN_PROTEIN_DIR / "complex.inpcrd"))
        rec_res = list(range(0, 7))
        lig_res = list(range(7, top.n_residues))

        # Residue 1 is ALA -> rejected cleanly
        with pytest.raises(ValueError, match="already alanine"):
            compute_alanine_scan_single_frame(
                top, coords, 1, receptor_residues=rec_res, ligand_residues=lig_res
            )

        # Residue 2 is GLU -> succeeds
        res = compute_alanine_scan_single_frame(
            top, coords, 2, receptor_residues=rec_res, ligand_residues=lig_res
        )
        assert res.residue_index == 2
        assert res.original_residue == "GLU"
        assert res.mutant_residue == "ALA"
        assert res.delta_delta_total == pytest.approx(
            res.mutant.mean_delta_total - res.wild_type.mean_delta_total, abs=1e-10
        )

        # Trajectory alanine scan
        traj_path = tmp_path / "ala.mdcrd"
        _write_mdcrd(traj_path, [coords, coords])
        traj_res = compute_alanine_scan(
            top, str(traj_path), 2, receptor_residues=rec_res, ligand_residues=lig_res
        )
        assert len(traj_res.wild_type.frames) == 2
        assert len(traj_res.mutant.frames) == 2
        assert traj_res.delta_delta_total == pytest.approx(res.delta_delta_total, abs=1e-2)

    def test_inp2_cavity_dispersion_nonpolar(self):
        top = read_prmtop(str(PROTEIN_PROTEIN_DIR / "complex.prmtop"))
        coords, _ = read_inpcrd(str(PROTEIN_PROTEIN_DIR / "complex.inpcrd"))

        sa_inp1 = SaParams()
        assert sa_inp1.nonpolar_model == NonpolarModel.LinearSasa
        e1 = compute_sa_energy(top, coords, sa_inp1)
        assert e1.dispersion == 0.0
        assert e1.cavity == pytest.approx(e1.total, abs=1e-12)

        sa_inp2 = SaParams.cavity_dispersion()
        assert sa_inp2.nonpolar_model == NonpolarModel.CavityDispersion
        e2 = compute_sa_energy(top, coords, sa_inp2)
        assert e2.cavity > 0.0
        assert e2.dispersion < 0.0
        assert e2.total == pytest.approx(e2.cavity + e2.dispersion, abs=1e-12)
        assert e2.per_atom_dispersion().sum() == pytest.approx(e2.dispersion, abs=1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
