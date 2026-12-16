"""Tests for reusable Python model classes: MmModel, GbEvaluator, SasaModel, BindingModel."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import rust_simulation_tools as rst


@pytest.fixture(scope="module")
def peptide_system():
    builder = rst.SystemBuilder()
    builder.load_protein_ff19sb()
    system = builder.load_pdb("crates/tleap/tests/fixtures/ff19sb_peptide/peptide.pdb")
    topo = builder.parameterize(system)
    return topo, system.positions


def test_mm_model_parity_forces_trajectory_and_validation(peptide_system):
    topo, coords = peptide_system
    model = rst.MmModel(topo)
    assert model.n_atoms == topo.n_atoms

    ref = rst.compute_mm_energy(topo, coords)
    got = model.energy(coords)
    assert got.total() == pytest.approx(ref.total(), abs=1e-12)
    assert got.bond == pytest.approx(ref.bond, abs=1e-12)
    assert got.vdw == pytest.approx(ref.vdw, abs=1e-12)
    assert got.elec == pytest.approx(ref.elec, abs=1e-12)

    # Non-contiguous view parity
    assert model.energy(np.asfortranarray(coords)).total() == pytest.approx(ref.total(), abs=1e-12)

    # Energy + forces
    e_f, forces = model.energy_forces(coords)
    assert e_f.total() == pytest.approx(ref.total(), abs=1e-12)
    assert forces.shape == (topo.n_atoms, 3)
    assert np.all(np.isfinite(forces))

    # Multi-frame trajectory
    traj = np.stack([coords, coords + 0.05])
    energies = model.energy_trajectory(traj)
    assert len(energies) == 2
    assert energies[0].total() == pytest.approx(ref.total(), abs=1e-12)
    assert energies[1].total() == pytest.approx(rst.compute_mm_energy(topo, traj[1]).total(), abs=1e-12)

    # Validation
    with pytest.raises(ValueError):
        model.energy(np.zeros((topo.n_atoms, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        model.energy(np.zeros((topo.n_atoms + 1, 3), dtype=np.float64))


def test_gb_evaluator_parity_forces_born_radii_and_trajectory(peptide_system):
    topo, coords = peptide_system
    params = rst.GbParams(model=rst.GbModel.ObcII)
    evaluator = rst.GbEvaluator(topo, gb_params=params)
    assert evaluator.n_atoms == topo.n_atoms
    assert evaluator.params.model == rst.GbModel.ObcII

    ref = rst.compute_gb_energy(topo, coords, gb_params=params)
    got = evaluator.energy(coords)
    assert got.total == pytest.approx(ref.total, abs=1e-12)
    np.testing.assert_allclose(got.born_radii(), ref.born_radii(), atol=1e-12)

    # Non-contiguous view parity
    assert evaluator.energy(np.asfortranarray(coords)).total == pytest.approx(ref.total, abs=1e-12)

    # Energy + forces
    e_f, forces = evaluator.energy_forces(coords)
    assert e_f.total == pytest.approx(ref.total, abs=1e-12)
    assert forces.shape == (topo.n_atoms, 3)
    assert np.all(np.isfinite(forces))

    # Born radii
    br = evaluator.born_radii(coords)
    assert br.shape == (topo.n_atoms,)
    assert np.all(br > 0.0)

    # Trajectory
    traj = np.stack([coords, coords + 0.05])
    energies = evaluator.energy_trajectory(traj)
    assert len(energies) == 2
    assert energies[0].total == pytest.approx(ref.total, abs=1e-12)

    # Validation
    with pytest.raises(ValueError):
        evaluator.energy(np.zeros((topo.n_atoms, 4), dtype=np.float64))


def test_sasa_model_array_and_topology_parity(peptide_system):
    topo, coords = peptide_system
    radii = topo.radii()
    res_idx = topo.atom_residue_indices()

    # Array-constructed SasaModel
    model = rst.SasaModel(radii, residue_indices=res_idx, probe_radius=1.4, n_sphere_points=200)
    ref = rst.calculate_sasa(coords, radii, res_idx, probe_radius=1.4, n_sphere_points=200)
    got = model.evaluate(coords)
    assert got["total"] == pytest.approx(ref["total"], abs=1e-12)
    np.testing.assert_allclose(got["per_atom"], ref["per_atom"], atol=1e-12)
    np.testing.assert_allclose(got["per_residue"], ref["per_residue"], atol=1e-12)
    assert model.total(coords) == pytest.approx(ref["total"], abs=1e-12)
    np.testing.assert_allclose(model.per_atom(coords), ref["per_atom"], atol=1e-12)
    np.testing.assert_allclose(model.per_residue(coords), ref["per_residue"], atol=1e-12)

    # Topology-constructed SasaModel + trajectory + array-native totals_trajectory
    topo_model = rst.SasaModel.from_topology(topo, probe_radius=1.4, n_sphere_points=200)
    traj = np.stack([coords, coords + 0.1])
    ref_traj = rst.compute_sasa_trajectory_from_topology(
        topo, traj, probe_radius=1.4, n_sphere_points=200
    )
    got_traj = topo_model.evaluate_trajectory(traj)
    np.testing.assert_allclose(got_traj["total"], ref_traj["total"], atol=1e-12)
    np.testing.assert_allclose(got_traj["per_atom"], ref_traj["per_atom"], atol=1e-12)
    np.testing.assert_allclose(topo_model.totals_trajectory(traj), ref_traj["total"], atol=1e-12)

    # Validation
    with pytest.raises(ValueError):
        model.evaluate(np.zeros((topo.n_atoms, 2), dtype=np.float64))


def test_binding_model_parity_and_decomposition(peptide_system):
    topo, coords = peptide_system
    n_res = topo.n_residues
    assert n_res >= 2
    rec_res = list(range(n_res - 1))
    lig_res = [n_res - 1]

    gb_params = rst.GbParams(model=rst.GbModel.ObcII)
    sa_params = rst.SaParams(n_sphere_points=200)

    model = rst.BindingModel(
        topo,
        receptor_residues=rec_res,
        ligand_residues=lig_res,
        gb_params=gb_params,
        sa_params=sa_params,
        allow_covalent_cuts=True,
    )
    assert model.complex_topology.n_atoms == topo.n_atoms
    assert model.receptor_topology.n_atoms + model.ligand_topology.n_atoms == topo.n_atoms

    ref = rst.compute_binding_energy_single_frame(
        topo,
        coords,
        receptor_residues=rec_res,
        ligand_residues=lig_res,
        gb_params=gb_params,
        sa_params=sa_params,
        allow_covalent_cuts=True,
    )
    got = model.evaluate_frame(coords)
    assert got.delta_total == pytest.approx(ref.delta_total, abs=1e-10)
    assert got.delta_mm == pytest.approx(ref.delta_mm, abs=1e-10)
    assert got.delta_polar == pytest.approx(ref.delta_polar, abs=1e-10)
    assert got.delta_sa == pytest.approx(ref.delta_sa, abs=1e-10)

    # Decomposition parity
    ref_decomp = rst.decompose_binding_energy(
        topo,
        coords,
        receptor_residues=rec_res,
        ligand_residues=lig_res,
        gb_params=gb_params,
        sa_params=sa_params,
        allow_covalent_cuts=True,
    )
    got_decomp = model.decompose_frame(coords)
    assert len(got_decomp.receptor_residues) == len(ref_decomp.receptor_residues)
    assert len(got_decomp.ligand_residues) == len(ref_decomp.ligand_residues)
    for g, r in zip(got_decomp.receptor_residues, ref_decomp.receptor_residues):
        assert g.total() == pytest.approx(r.total(), abs=1e-10)
    for g, r in zip(got_decomp.ligand_residues, ref_decomp.ligand_residues):
        assert g.total() == pytest.approx(r.total(), abs=1e-10)

    # Multithreaded reuse
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: model.evaluate_frame(coords).delta_total, range(4)))
    for val in results:
        assert val == pytest.approx(ref.delta_total, abs=1e-10)
