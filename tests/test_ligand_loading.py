"""Tests for SystemBuilder.load_ligand charge_method selection in Python bindings."""

from pathlib import Path

import numpy as np
import pytest

import rust_simulation_tools as rst

METHANOL_SDF = (
    Path(__file__).resolve().parent
    / "antechamber_validation"
    / "methanol.sdf"
)
ACETAMINOPHEN_SDF = (
    Path(__file__).resolve().parent.parent
    / "crates"
    / "antechamber"
    / "tests"
    / "fixtures"
    / "ligands"
    / "acetaminophen.sdf"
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


def test_load_ligand_auto_fallback_and_opt_out(tmp_path):
    builder = rst.SystemBuilder()
    builder.load_gaff2()
    sys = builder.load_ligand(
        str(ACETAMINOPHEN_SDF),
        charge_method="gasteiger",
        optimize_geometry=False,
        auto_fallback=True,
        allow_attn=False,
    )
    prmtop = tmp_path / "acetaminophen.prmtop"
    builder.write_prmtop(sys, str(prmtop))
    topo = rst.read_prmtop(str(prmtop))
    assert topo.n_atoms == sys.n_atoms

    # Opt-out leaves missing GAFF2 terms un-estimated
    builder_no_fb = rst.SystemBuilder()
    builder_no_fb.load_gaff2()
    sys_no_fb = builder_no_fb.load_ligand(
        str(ACETAMINOPHEN_SDF),
        charge_method="gasteiger",
        optimize_geometry=False,
        auto_fallback=False,
    )
    with pytest.raises(OSError, match="Missing"):
        builder_no_fb.write_prmtop(sys_no_fb, str(tmp_path / "fail.prmtop"))


def test_standalone_parmchk2_and_optimize_geometry(tmp_path):
    mol2_path = tmp_path / "acetaminophen.mol2"
    frcmod_path = tmp_path / "acetaminophen.frcmod"
    rst.parameterize_ligand(
        str(ACETAMINOPHEN_SDF),
        str(mol2_path),
        net_charge=0,
        charge_method="gasteiger",
        optimize_geometry=False,
    )
    res = rst.parmchk2(str(mol2_path), output_path=str(frcmod_path), allow_attn=False)
    assert not res.has_attn
    assert len(res.terms) > 0
    assert res.max_penalty >= 0.0
    assert frcmod_path.is_file()
    assert "BOND" in res.to_frcmod_string()
    assert all(t.kind in {"BOND", "ANGLE", "DIHE", "IMPROPER"} for t in res.terms)


def test_am1_gradient_and_geometry_optimization():
    z = np.array([8, 1, 1], dtype=np.int64)
    coords = np.array(
        [[0.0, 0.0, 0.0], [0.996, 0.575, 0.0], [-0.996, 0.575, 0.0]],
        dtype=np.float64,
    )
    grad = rst.compute_am1_gradient(z, coords, charge=0)
    assert grad.shape == (3, 3)
    assert np.allclose(grad.sum(axis=0), 0.0, atol=1e-8)

    opt = rst.optimize_am1_geometry(z, coords, charge=0)
    assert opt.converged
    assert opt.rms_gradient < 0.05
    assert opt.coords.shape == (3, 3)
    assert opt.charges.shape == (3,)
    assert opt.gradient.shape == (3, 3)
    assert opt.n_steps > 0
    r_oh = np.linalg.norm(opt.coords[1] - opt.coords[0])
    assert abs(r_oh - 0.961) < 0.01


def test_attn_fail_fast_and_allow_attn_in_python(tmp_path):
    borane_sdf = tmp_path / "borane.sdf"
    borane_sdf.write_text(
        "borane\n"
        "     RDKit          3D\n"
        "\n"
        "  4  3  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 B   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.1900    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   -0.5950    1.0306    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   -0.5950   -1.0306    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "  1  3  1  0\n"
        "  1  4  1  0\n"
        "M  END\n"
        "$$$$\n"
    )

    builder = rst.SystemBuilder()
    builder.load_gaff2()
    with pytest.raises(ValueError, match="ATTN"):
        builder.load_ligand(
            str(borane_sdf),
            charge_method="gasteiger",
            auto_fallback=True,
            allow_attn=False,
        )

    sys_ok = builder.load_ligand(
        str(borane_sdf),
        charge_method="gasteiger",
        auto_fallback=True,
        allow_attn=True,
    )
    assert sys_ok.n_atoms == 4

    mol2_path = tmp_path / "borane.mol2"
    rst.parameterize_ligand(
        str(borane_sdf),
        str(mol2_path),
        charge_method="gasteiger",
        optimize_geometry=False,
    )
    with pytest.raises(ValueError, match="ATTN"):
        rst.parmchk2(str(mol2_path), allow_attn=False)

    res = rst.parmchk2(str(mol2_path), allow_attn=True)
    assert res.has_attn
    assert "ATTN, need revision" in res.to_frcmod_string()
