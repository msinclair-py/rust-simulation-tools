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


def test_born_radii_sets_hmr_and_topology_write_prmtop(tmp_path):
    builder, system = _load_peptide()
    default_topo = builder.parameterize(system)

    # Default is mbondi; each BornRadiiSet matches Topology.with_born_radii.
    for rset in (
        rst.BornRadiiSet.Bondi,
        rst.BornRadiiSet.Mbondi,
        rst.BornRadiiSet.Mbondi2,
        rst.BornRadiiSet.Mbondi3,
    ):
        builder.set_born_radii(rset)
        built = builder.parameterize(system)
        transformed = default_topo.with_born_radii(rset)
        np.testing.assert_allclose(built.radii(), transformed.radii())
        np.testing.assert_allclose(built.screen(), transformed.screen())

    # Immutability + HMR mass conservation + error handling.
    orig_masses = default_topo.masses().copy()
    hmr_topo = default_topo.repartition_hydrogen_masses()
    np.testing.assert_allclose(default_topo.masses(), orig_masses)
    np.testing.assert_allclose(hmr_topo.masses().sum(), orig_masses.sum(), rtol=0, atol=1e-10)
    assert not np.allclose(hmr_topo.masses(), orig_masses)

    with pytest.raises(ValueError):
        default_topo.repartition_hydrogen_masses(target_h_mass=0.0)
    with pytest.raises(ValueError):
        default_topo.repartition_hydrogen_masses(target_h_mass=float("nan"))
    with pytest.raises(ValueError):
        default_topo.repartition_hydrogen_masses(target_h_mass=50.0)

    # Direct Topology -> Prmtop serialization after subset + Born radii + HMR.
    sub_indices = default_topo.select_atoms("resid 1")
    sub = (
        rst.extract_subtopology(default_topo, sub_indices)
        .with_born_radii(rst.BornRadiiSet.Mbondi3)
        .repartition_hydrogen_masses(3.024, False)
    )
    out_prmtop = tmp_path / "transformed.prmtop"
    sub.write_prmtop(str(out_prmtop))
    reloaded = rst.read_prmtop(str(out_prmtop))

    assert reloaded.n_atoms == sub.n_atoms
    np.testing.assert_allclose(reloaded.masses(), sub.masses(), atol=1e-6)
    np.testing.assert_allclose(reloaded.radii(), sub.radii(), atol=1e-6)
    np.testing.assert_allclose(reloaded.screen(), sub.screen(), atol=1e-6)


def test_embedded_force_fields_and_active_water_model():
    builder = rst.SystemBuilder()
    assert builder.water_model is None

    # All embedded force field loaders succeed.
    builder.load_protein_ff14sb()
    builder.load_phosaa19sb()
    builder.load_dna_ol15()
    builder.load_dna_ol21()
    builder.load_rna_ol3()
    builder.load_rna_shaw()

    # OPC -> 4-point water solvation
    builder.load_water_opc()
    assert builder.water_model == "opc"
    sys_opc = builder.load_pdb(str(PEPTIDE_PDB))
    n_solute = sys_opc.n_atoms
    builder.solvate_box(sys_opc, buffer=6.0)
    assert sys_opc.n_atoms > n_solute
    assert (sys_opc.n_atoms - n_solute) % 4 == 0

    # TIP3P -> 3-point water solvation + ionsjc_tip3p
    builder.load_water_tip3p()
    assert builder.water_model == "tip3p"
    sys_tip3p = builder.load_pdb(str(PEPTIDE_PDB))
    builder.solvate_box(sys_tip3p, buffer=6.0)
    assert sys_tip3p.n_atoms > n_solute
    assert (sys_tip3p.n_atoms - n_solute) % 3 == 0
    builder.add_ions(sys_tip3p, "Na+", 1)
    topo = builder.parameterize(sys_tip3p)
    assert topo.n_atoms == sys_tip3p.n_atoms


def test_prepare_residue_write_lib_and_register_template(tmp_path):
    mol2 = """@<TRIPOS>MOLECULE
CAPPED
 7 6 0 0 0
SMALL
USER_CHARGES

@<TRIPOS>ATOM
      1 C_CAP       0.0000    0.0000    0.0000 c         1 CAP     0.5000
      2 O_CAP       0.0000    1.2000    0.0000 o         1 CAP    -0.4000
      3 N           1.3000    0.0000    0.0000 n         1 CAP    -0.4000
      4 CA          2.7000    0.0000    0.0000 c3        1 CAP     0.1000
      5 C           3.5000    1.3000    0.0000 c         1 CAP     0.5000
      6 N_CAP       4.8000    1.3000    0.0000 n         1 CAP    -0.5000
      7 H_CAP       5.3000    2.1000    0.0000 hn        1 CAP     0.2000
@<TRIPOS>BOND
     1     1     2 1
     2     1     3 1
     3     3     4 1
     4     4     5 1
     5     5     6 1
     6     6     7 1
"""
    mol2_path = tmp_path / "capped.mol2"
    mol2_path.write_text(mol2)

    tmpl = rst.prepare_residue(
        str(mol2_path),
        "COV",
        head_atom="N",
        tail_atom="C",
        omit_atoms=["C_CAP", "O_CAP", "N_CAP", "H_CAP"],
        net_charge=0.0,
    )
    assert isinstance(tmpl, rst.ResidueTemplate)
    assert tmpl.name == "COV"
    assert tmpl.n_atoms == 3
    assert tmpl.atom_names == ["N", "CA", "C"]
    assert tmpl.atom_types == ["n", "c3", "c"]
    assert tmpl.head_atom == 0
    assert tmpl.tail_atom == 2
    assert np.isclose(tmpl.charges.sum(), 0.0, atol=1e-12)

    # Write .lib via both method and module function
    lib_path_1 = tmp_path / "cov_method.lib"
    lib_path_2 = tmp_path / "cov_fn.lib"
    tmpl.write_lib(str(lib_path_1))
    rst.write_lib([tmpl], str(lib_path_2))
    assert lib_path_1.read_text() == lib_path_2.read_text()
    assert "!entry.COV.unit.atoms" in tmpl.to_lib_string()

    # Register in-memory on SystemBuilder and also reload from written .lib
    builder = rst.SystemBuilder()
    builder.register_residue_template(tmpl)
    builder.load_custom_lib(str(lib_path_1))


def test_missing_atom_reconstruction_renamer_disulfides_and_add_bond(tmp_path):
    builder = rst.SystemBuilder()
    builder.load_protein_ff19sb()

    assert builder.auto_detect_disulfides is True

    cys_pdb = tmp_path / "cys_tri.pdb"
    cys_pdb.write_text(
        "SSBOND   1 CYS A    1    CYS A    3                          1555   1555  2.05\n"
        "ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  CYS A   1       1.458   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C   CYS A   1       2.009   1.420   0.000  1.00  0.00           C\n"
        "ATOM      4  O   CYS A   1       1.251   2.390   0.000  1.00  0.00           O\n"
        "ATOM      5  CB  CYS A   1       1.986  -0.760  -1.217  1.00  0.00           C\n"
        "ATOM      6  SG  CYS A   1       1.500  -2.500  -1.200  1.00  0.00           S\n"
        "ATOM      7  HG  CYS A   1       2.500  -3.000  -1.200  1.00  0.00           H\n"
        "ATOM      8  N   HIS A   2       3.326   1.550   0.000  1.00  0.00           N\n"
        "ATOM      9  CA  HIS A   2       4.010   2.830   0.000  1.00  0.00           C\n"
        "ATOM     10  C   HIS A   2       5.510   2.600   0.000  1.00  0.00           C\n"
        "ATOM     11  O   HIS A   2       6.050   1.500   0.000  1.00  0.00           O\n"
        "ATOM     12  CB  HIS A   2       3.550   3.650  -1.210  1.00  0.00           C\n"
        "ATOM     13  N   CYS A   3       6.180   3.740   0.000  1.00  0.00           N\n"
        "ATOM     14  CA  CYS A   3       7.620   3.800   0.000  1.00  0.00           C\n"
        "ATOM     15  C   CYS A   3       8.200   5.200   0.000  1.00  0.00           C\n"
        "ATOM     16  O   CYS A   3       7.500   6.200   0.000  1.00  0.00           O\n"
        "ATOM     17  CB  CYS A   3       4.000  -0.900  -1.200  1.00  0.00           C\n"
        "ATOM     18  SG  CYS A   3       3.550  -2.500  -1.200  1.00  0.00           S\n"
        "ATOM     19  HG  CYS A   3       4.200  -3.200  -1.200  1.00  0.00           H\n"
        "END\n"
    )

    # Auto-detect disulfides + residue_renamer (HIS -> HIP) + missing atom reconstruction.
    sys_auto = builder.load_pdb(
        str(cys_pdb),
        residue_renamer=lambda chain, seq, name: "HIP" if name == "HIS" else None,
    )
    # NCYX (12) + HIP (18) + CCYX (11) = 41 atoms, net charge +1.0 (N-term +1, HIP +1, C-term -1).
    assert sys_auto.n_atoms == 41
    assert np.isclose(sys_auto.total_charge, 1.0, atol=1e-4)
    topo_auto = builder.parameterize(sys_auto)
    assert topo_auto.n_atoms == 41

    # Opt-out of automatic disulfide detection keeps CYS + HG: NCYS (13) + HIE (17) + CCYS (12) = 42.
    builder.set_auto_detect_disulfides(False)
    assert builder.auto_detect_disulfides is False
    sys_no_ss = builder.load_pdb(str(cys_pdb))
    assert sys_no_ss.n_atoms == 42

    # Manual add_bond / add_bond_by_name on CYX + error validation.
    cyx_pdb = tmp_path / "cyx_tri.pdb"
    cyx_pdb.write_text(cys_pdb.read_text().replace(" CYS ", " CYX "))
    sys_manual = builder.load_pdb(str(cyx_pdb))
    builder.add_bond_by_name(sys_manual, 0, "SG", 2, "SG")
    sys_manual.add_bond_by_name(0, "SG", 2, "SG")  # idempotent
    builder.parameterize(sys_manual)

    with pytest.raises(ValueError):
        builder.add_bond(sys_manual, 0, 0)
    with pytest.raises(ValueError):
        sys_manual.add_bond(0, sys_manual.n_atoms)
    with pytest.raises(TypeError):
        builder.load_pdb(str(cys_pdb), residue_renamer="not_callable")  # type: ignore[arg-type]

    def _boom(_chain: str, _seq: int, _name: str) -> str | None:
        raise RuntimeError("hook failed")

    with pytest.raises(RuntimeError, match="hook failed"):
        builder.load_pdb(str(cys_pdb), residue_renamer=_boom)
