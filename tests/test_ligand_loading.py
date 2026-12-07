"""Tests for SystemBuilder.load_ligand charge_method selection in Python bindings."""

from pathlib import Path

import pytest

import rust_simulation_tools as rst

METHANOL_SDF = (
    Path(__file__).resolve().parent
    / "antechamber_validation"
    / "methanol.sdf"
)


def test_load_ligand_default_am1bcc_and_gasteiger(tmp_path):
    builder = rst.SystemBuilder()
    builder.load_gaff2()

    am1bcc_sys = builder.load_ligand(str(METHANOL_SDF))
    none_sys = builder.load_ligand(str(METHANOL_SDF), charge_method=None)
    gasteiger_sys = builder.load_ligand(
        str(METHANOL_SDF), net_charge=0, charge_method="gasteiger"
    )

    assert am1bcc_sys.n_atoms == 6
    assert none_sys.n_atoms == 6
    assert gasteiger_sys.n_atoms == 6
    assert abs(am1bcc_sys.total_charge) < 1e-3
    assert abs(none_sys.total_charge) < 1e-3
    assert abs(gasteiger_sys.total_charge) < 1e-3

    am1_prmtop = tmp_path / "am1.prmtop"
    none_prmtop = tmp_path / "none.prmtop"
    gas_prmtop = tmp_path / "gas.prmtop"
    builder.write_prmtop(am1bcc_sys, str(am1_prmtop))
    builder.write_prmtop(none_sys, str(none_prmtop))
    builder.write_prmtop(gasteiger_sys, str(gas_prmtop))

    am1_topo = rst.read_prmtop(str(am1_prmtop))
    none_topo = rst.read_prmtop(str(none_prmtop))
    gas_topo = rst.read_prmtop(str(gas_prmtop))

    # Passing charge_method=None matches the default AM1-BCC charges.
    assert am1_topo.charges() == pytest.approx(none_topo.charges())
    # Oxygen partial charge differs meaningfully between AM1-BCC and Gasteiger.
    assert abs(am1_topo.charges()[1] - gas_topo.charges()[1]) > 0.05


def test_load_ligand_rejects_unknown_charge_method():
    builder = rst.SystemBuilder()
    with pytest.raises(ValueError, match="Unknown charge method"):
        builder.load_ligand(str(METHANOL_SDF), charge_method="resp")
