"""Tests for unified Subset selection VMD type queries and minimization restraints (#60)."""

from pathlib import Path

import numpy as np
import pytest

from rust_simulation_tools import (
    FingerprintSession,
    MinimizeConfig,
    minimize,
    minimize_topology,
    read_inpcrd,
    read_prmtop,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SOLVATED_PEPTIDE_DIR = REPO_ROOT / "crates" / "tleap" / "tests" / "fixtures" / "solvated_peptide"


def _write_inpcrd(path: Path, coords: np.ndarray, box_dims: tuple[float, float, float] | None = None) -> None:
    lines = ["test inpcrd", f"{len(coords):6d}"]
    flat = coords.reshape(-1)
    for i in range(0, len(flat), 6):
        chunk = flat[i : i + 6]
        lines.append("".join(f"{v:12.7f}" for v in chunk))
    if box_dims is not None:
        bx, by, bz = box_dims
        lines.append(f"{bx:12.7f}{by:12.7f}{bz:12.7f}{90.0:12.7f}{90.0:12.7f}{90.0:12.7f}")
    path.write_text("\n".join(lines) + "\n")


def _load_solvated_peptide_coords_and_box() -> tuple[np.ndarray, tuple[float, float, float]]:
    pdb_lines = (SOLVATED_PEPTIDE_DIR / "solvated.pdb").read_text().splitlines()
    box_dims = None
    coords = []
    for line in pdb_lines:
        if line.startswith("CRYST1"):
            box_dims = (float(line[6:15]), float(line[15:24]), float(line[24:33]))
        elif line.startswith(("ATOM  ", "HETATM")):
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    assert box_dims is not None
    return np.asarray(coords, dtype=np.float64), box_dims


def test_vmd_type_matches_amber_atom_types_and_rejects_mismatched_coordinates():
    topo = read_prmtop(str(SOLVATED_PEPTIDE_DIR / "reference.prmtop"))

    # Water oxygens are named "O" in PDB/prmtop, with AMBER atom type "OW".
    # Peptide carbonyl oxygens are named "O" with AMBER atom type "O".
    wat_ow = topo.select("type OW")
    pep_o = topo.select("type O")
    assert wat_ow.n_atoms > 0
    assert pep_o.n_atoms > 0
    assert set(wat_ow.unique_residue_names) == {"WAT"}
    assert "WAT" not in set(pep_o.unique_residue_names)

    # Digit-leading ff19SB AMBER atom type "2C" and quoted/escaped literal patterns
    two_c = topo.select("type 2C")
    assert two_c.n_atoms > 0
    assert list(topo.select("type '2C'").indices) == list(two_c.indices)
    assert list(topo.select(r"type 2C").indices) == list(two_c.indices)
    assert topo.select(r"type O\*").n_atoms == 0

    # build_selection and FingerprintSession stay synchronized on duplicate residue indices
    grouped = topo.build_selection([0, 1, 0])
    assert list(grouped["residue_indices"]) == [0, 1]
    assert len(grouped["residue_offsets"]) == 3
    assert len(grouped["residue_labels"]) == 2

    solute_prmtop = str(REPO_ROOT / "crates" / "mmpbsa" / "tests" / "fixtures" / "solute" / "solute.prmtop")
    session = FingerprintSession(solute_prmtop)
    session.set_target_residues([0, 1, 0])
    session.set_binder_residues([2, 3, 2])
    assert session.n_fingerprint_residues == 2
    assert session.target_residue_indices == [0, 1]
    assert session.binder_residue_indices == [2, 3]
    assert len(session.residue_labels) == 2

    # Mismatched coordinate counts or shapes raise ValueError rather than panicking
    with pytest.raises(ValueError):
        topo.select("protein", coordinates=np.zeros((3, 3)))
    with pytest.raises(ValueError):
        topo.select_atoms("protein", coordinates=np.zeros((3, 3)))
    with pytest.raises(ValueError):
        topo.select("protein", coordinates=np.zeros((topo.n_atoms, 2)))

    sel = topo.select("backbone")
    with pytest.raises(ValueError):
        sel.set_positions(np.zeros((3, 3)))
    valid_coords = np.zeros((topo.n_atoms, 3))
    sel.set_positions(valid_coords)
    assert sel.has_positions
    assert sel.positions.shape == (sel.n_atoms, 3)


def test_minimize_config_restraints_forms_alias_and_mutual_exclusion(tmp_path: Path):
    solute_dir = REPO_ROOT / "crates" / "mmpbsa" / "tests" / "fixtures" / "solute"
    prmtop = str(solute_dir / "solute.prmtop")
    inpcrd = str(solute_dir / "solute.inpcrd")
    topo = read_prmtop(prmtop)

    # Passing both restraints and restraint_mask raises ValueError; restraint_mask stays string-only
    with pytest.raises(ValueError, match="restraints.*restraint_mask"):
        MinimizeConfig(restraints="backbone", restraint_mask="backbone", restraint_weight=10.0)
    with pytest.raises(TypeError):
        MinimizeConfig(restraint_mask=[0, 1, 2], restraint_weight=10.0)

    cfg_str = MinimizeConfig(restraints="backbone", restraint_weight=10.0)
    assert cfg_str.restraints == "backbone"
    assert cfg_str.restraint_mask == "backbone"
    cfg_idx = MinimizeConfig(restraints=[0, 1, 2], restraint_weight=10.0)
    assert cfg_idx.restraints == [0, 1, 2]
    assert cfg_idx.restraint_mask is None

    # Backward-compatible restraint_mask alias matches restraints="backbone"
    r_new = minimize_topology(
        topo,
        inpcrd,
        config=MinimizeConfig(max_cycles=5, sd_cycles=5, restraints="backbone", restraint_weight=10.0),
    )
    r_alias = minimize_topology(
        topo,
        inpcrd,
        config=MinimizeConfig(max_cycles=5, sd_cycles=5, restraint_mask="backbone", restraint_weight=10.0),
    )
    assert r_new.final_energy == pytest.approx(r_alias.final_energy, rel=1e-12)
    assert r_new.energy_components.restraint == pytest.approx(
        r_alias.energy_components.restraint, rel=1e-12
    )

    # Selection object, Python list, NumPy array, and legacy comma-separated indices all agree
    sel_first3 = topo.select("index 0,1,2")
    expected = minimize_topology(
        topo,
        inpcrd,
        config=MinimizeConfig(max_cycles=5, sd_cycles=5, restraints=sel_first3, restraint_weight=15.0),
    )
    for spec in [[0, 1, 2], np.array([2, 0, 1]), "0, 1, 2"]:
        got = minimize(
            prmtop,
            inpcrd,
            config=MinimizeConfig(max_cycles=5, sd_cycles=5, restraints=spec, restraint_weight=15.0),
        )
        assert got.final_energy == pytest.approx(expected.final_energy, rel=1e-12)
        assert got.energy_components.restraint == pytest.approx(
            expected.energy_components.restraint, rel=1e-12
        )


def test_solvated_backbone_restraint_leaves_water_oxygens_free_and_invalid_restraints_raise(
    tmp_path: Path,
):
    prmtop = str(SOLVATED_PEPTIDE_DIR / "reference.prmtop")
    topo = read_prmtop(prmtop)
    coords, box_dims = _load_solvated_peptide_coords_and_box()
    inpcrd_path = tmp_path / "solvated.inpcrd"
    out_path = tmp_path / "minimized.inpcrd"
    _write_inpcrd(inpcrd_path, coords, box_dims)

    res = minimize_topology(
        topo,
        str(inpcrd_path),
        config=MinimizeConfig(
            max_cycles=60,
            sd_cycles=30,
            initial_step_size=0.05,
            cutoff=8.0,
            restraints="backbone",
            restraint_weight=500.0,
        ),
        output=str(out_path),
    )
    assert np.isfinite(res.final_energy)

    # Exact equivalence with `protein and backbone` proves zero restraint term on water oxygens
    explicit_prot_bb = minimize_topology(
        topo,
        str(inpcrd_path),
        config=MinimizeConfig(
            max_cycles=60,
            sd_cycles=30,
            initial_step_size=0.05,
            cutoff=8.0,
            restraints="protein and backbone",
            restraint_weight=500.0,
        ),
    )
    assert res.final_energy == pytest.approx(explicit_prot_bb.final_energy, rel=1e-12)
    assert res.energy_components.restraint == pytest.approx(
        explicit_prot_bb.energy_components.restraint, rel=1e-12
    )

    minimized_coords, _ = read_inpcrd(str(out_path))
    bb_sel = topo.select("backbone")
    wat_o_indices = topo.select("water and name O").indices
    assert len(wat_o_indices) > 0
    assert "WAT" not in set(bb_sel.unique_residue_names)

    # Compare against explicitly freezing water oxygens (the old broken "backbone" behavior)
    frozen_wat_out = tmp_path / "frozen_wat.inpcrd"
    frozen_wat_res = minimize_topology(
        topo,
        str(inpcrd_path),
        config=MinimizeConfig(
            max_cycles=60,
            sd_cycles=30,
            initial_step_size=0.05,
            cutoff=8.0,
            restraints="backbone or (water and name O)",
            restraint_weight=500.0,
        ),
        output=str(frozen_wat_out),
    )
    frozen_wat_coords, _ = read_inpcrd(str(frozen_wat_out))

    bb_disp = np.linalg.norm(minimized_coords[bb_sel.indices] - coords[bb_sel.indices], axis=1)
    wat_o_disp = np.linalg.norm(minimized_coords[wat_o_indices] - coords[wat_o_indices], axis=1)
    frozen_wat_o_disp = np.linalg.norm(
        frozen_wat_coords[wat_o_indices] - coords[wat_o_indices], axis=1
    )
    assert np.max(bb_disp) < 0.05
    assert np.max(wat_o_disp) > 0.3
    assert np.mean(wat_o_disp) > 2.0 * np.mean(frozen_wat_o_disp)
    assert frozen_wat_res.energy_components.restraint > 10.0 * res.energy_components.restraint

    # Positive restraint_weight with invalid, out-of-range, or 0-atom selection raises ValueError
    with pytest.raises(ValueError):
        MinimizeConfig(restraints=[-1], restraint_weight=10.0)

    for bad_spec in [
        ":WAT",
        "resname NONEXISTENT",
        "none",
        [topo.n_atoms + 10],
        f"0, {topo.n_atoms + 10}",
        [],
        topo.select("none"),
    ]:
        cfg = MinimizeConfig(
            max_cycles=2,
            cutoff=8.0,
            restraints=bad_spec,
            restraint_weight=10.0,
        )
        with pytest.raises(ValueError):
            minimize_topology(topo, str(inpcrd_path), config=cfg)
