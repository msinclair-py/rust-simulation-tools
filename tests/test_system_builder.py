"""Tests for System.positions, SystemBuilder.parameterize, in-memory minimize,
and IonCount validation in Python bindings."""

from pathlib import Path

import numpy as np
import pytest

import rust_simulation_tools as rst

PEPTIDE_PDB = (
    Path(__file__).resolve().parent.parent
    / "crates"
    / "tleap"
    / "tests"
    / "fixtures"
    / "ff19sb_peptide"
    / "peptide.pdb"
)


def _load_peptide():
    builder = rst.SystemBuilder()
    builder.load_protein_ff19sb()
    system = builder.load_pdb(str(PEPTIDE_PDB))
    return builder, system


def test_system_positions_and_in_memory_parameterize_to_minimize(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    builder, system = _load_peptide()

    positions = system.positions
    assert isinstance(positions, np.ndarray)
    assert positions.dtype == np.float64
    assert positions.shape == (system.n_atoms, 3)
    assert np.all(np.isfinite(positions))

    topology = builder.parameterize(system)
    assert isinstance(topology, rst.AmberTopology)
    assert topology.n_atoms == system.n_atoms

    titled = builder.parameterize(system, title="custom_title")
    assert isinstance(titled, rst.AmberTopology)
    assert titled.n_atoms == system.n_atoms

    cfg0 = rst.MinimizeConfig(max_cycles=0, cutoff=999.0)
    start = rst.minimize(topology, positions, config=cfg0)

    cfg = rst.MinimizeConfig(max_cycles=50, cutoff=999.0)
    res = rst.minimize(topology, positions, config=cfg)

    assert np.isfinite(res.final_energy)
    assert res.final_energy < start.final_energy
    # Zero files written to disk in the working directory.
    assert list(tmp_path.iterdir()) == []


def test_add_ions_rejects_bool_and_negative_int():
    builder = rst.SystemBuilder()
    builder.load_protein_ff19sb()
    builder.load_water_opc()
    system = builder.load_pdb(str(PEPTIDE_PDB))
    builder.solvate_box(system, buffer=6.0)

    with pytest.raises(TypeError):
        builder.add_ions(system, "Na+", True)

    with pytest.raises(TypeError):
        builder.add_ions(system, "Na+", False)

    with pytest.raises(ValueError, match="non-negative"):
        builder.add_ions(system, "Na+", -1)

    with pytest.raises(ValueError):
        builder.add_ions(system, "Na+", "not_valid")

    with pytest.raises(ValueError):
        builder.add_ions(system, "Na+", 0.0)

    with pytest.raises(ValueError):
        builder.add_ions(system, "Na+", float("nan"))


def test_write_amber_writes_explicit_paths(tmp_path):
    builder, system = _load_peptide()
    prmtop_path = tmp_path / "custom.parm7"
    inpcrd_path = tmp_path / "custom.rst7"

    builder.write_amber(system, str(prmtop_path), str(inpcrd_path))

    assert prmtop_path.exists()
    assert inpcrd_path.exists()

    topo = rst.read_prmtop(str(prmtop_path))
    coords, _ = rst.read_inpcrd(str(inpcrd_path))
    assert topo.n_atoms == system.n_atoms
    np.testing.assert_allclose(coords, system.positions, atol=1e-5)
