import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from rust_simulation_tools import (
    compute_ipsae,
    compute_ipsae2,
    compute_ipsae2_from_arrays,
    compute_ipsae_from_arrays,
)


def test_compute_ipsae_from_arrays_rejects_unknown_chain_type_and_bad_lengths():
    coords = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    chains = ["A", "A", "B", "B"]
    plddt = np.array([90.0, 85.0, 80.0, 75.0], dtype=np.float64)
    pae = np.full(16, 4.0, dtype=np.float64)

    with pytest.raises(ValueError, match="dna"):
        compute_ipsae_from_arrays(
            coords, chains, {"A": "protein", "B": "dna"}, plddt, pae
        )

    with pytest.raises(ValueError):
        compute_ipsae_from_arrays(
            coords, chains[:3], {"A": "protein", "B": "protein"}, plddt, pae
        )

    with pytest.raises(ValueError):
        compute_ipsae_from_arrays(
            coords[:, :2], chains, {"A": "protein", "B": "protein"}, plddt, pae
        )


def test_compute_ipsae_mmcif_matches_arrays_case_insensitive_chain_type(tmp_path: Path):
    mmcif_path = tmp_path / "complex.mmcif"
    mmcif_path.write_text(
        "\n".join(
            [
                "data_test",
                "loop_",
                "_atom_site.group_PDB",
                "_atom_site.id",
                "_atom_site.type_symbol",
                "_atom_site.label_atom_id",
                "_atom_site.label_alt_id",
                "_atom_site.label_comp_id",
                "_atom_site.label_asym_id",
                "_atom_site.label_seq_id",
                "_atom_site.Cartn_x",
                "_atom_site.Cartn_y",
                "_atom_site.Cartn_z",
                "_atom_site.occupancy",
                "_atom_site.B_iso_or_equiv",
                "_atom_site.auth_seq_id",
                "_atom_site.auth_asym_id",
                "_atom_site.pdbx_PDB_model_num",
                "ATOM 1 C CA . ALA A 1 0.0 0.0 0.0 1.0 90.0 1 A 1",
                "ATOM 2 C CA . ALA A 2 3.0 0.0 0.0 1.0 85.0 2 A 1",
                "ATOM 3 C 'C1'' . RA5 B 1 2.0 0.0 0.0 1.0 80.0 1 B 1",
                "ATOM 4 C 'C1'' . RU3 B 2 5.0 0.0 0.0 1.0 75.0 2 B 1",
            ]
        )
        + "\n"
    )
    coords = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    plddt = np.array([90.0, 85.0, 80.0, 75.0], dtype=np.float64)
    pae = np.full(16, 4.0, dtype=np.float64)

    from_mmcif = compute_ipsae(str(mmcif_path), plddt, pae)
    from_arrays = compute_ipsae_from_arrays(
        coords,
        ["A", "A", "B", "B"],
        {"A": "Protein", "B": "Nucleic_Acid"},
        plddt,
        pae,
    )

    for key in ("pDockQ", "pDockQ2", "LIS", "ipTM", "ipSAE"):
        assert from_mmcif["max_pairs"][0][key] == pytest.approx(
            from_arrays["max_pairs"][0][key], rel=1e-12
        )


_IPSAE2_MODEL_PDB = """\
ATOM      1 N    ALA A   1       0.000   0.000   0.000  1.00 90.00           N
ATOM      2 CA   ALA A   1       1.000   0.000   0.000  1.00 90.00           C
ATOM      3 C    ALA A   1       1.000   1.000   0.000  1.00 90.00           C
ATOM      4 N    ALA B   1      50.000   0.000   0.000  1.00 90.00           N
ATOM      5 CA   ALA B   1      51.000   0.000   0.000  1.00 90.00           C
ATOM      6 C    ALA B   1      51.000   1.000   0.000  1.00 90.00           C
HETATM    7 C1   ATP C   1       2.000   0.000   0.000  1.00 90.00           C
HETATM    8 C2   ATP C   1       2.000   1.000   0.000  1.00 90.00           C
HETATM    9 C3   ATP C   1       2.000   0.000   1.000  1.00 90.00           C
HETATM   10 MG    MG D   1       3.000   0.000   0.000  1.00 90.00          MG
END
"""

_IPSAE2_PAE = [
    [25.0, 25.0, 1.0, 2.0, 3.0, 1.0],
    [25.0, 25.0, 25.0, 25.0, 25.0, 25.0],
    [2.0, 25.0, 25.0, 25.0, 25.0, 1.0],
    [2.0, 25.0, 25.0, 25.0, 25.0, 1.0],
    [2.0, 25.0, 25.0, 25.0, 25.0, 1.0],
    [25.0, 25.0, 25.0, 25.0, 25.0, 25.0],
]


def test_compute_ipsae2_af3_boltz_chai1_and_groups(tmp_path: Path):
    pdb = tmp_path / "model.pdb"
    pae_json = tmp_path / "pae.json"
    summary_json = tmp_path / "summary.json"
    pdb.write_text(_IPSAE2_MODEL_PDB)
    pae_json.write_text(
        json.dumps(
            {"pae": _IPSAE2_PAE, "token_chain_ids": ["A", "B", "C", "C", "C", "D"]}
        )
    )
    summary_json.write_text(
        json.dumps(
            {
                "chain_pair_iptm": [
                    [0.0, 0.2, 0.8, 0.7],
                    [0.2, 0.0, 0.1, 0.01],
                    [0.8, 0.1, 0.0, 0.9],
                    [0.7, 0.01, 0.9, 0.0],
                ]
            }
        )
    )

    rows = compute_ipsae2(str(pdb), str(pae_json), confidence_path=str(summary_json))
    assert [(r["chn1"], r["chn2"]) for r in rows] == [("A", "C"), ("A", "D"), ("C", "D")]
    ac = rows[0]
    assert ac["type1"] == "prot" and ac["type2"] == "lig"
    assert ac["mol1"] == "AA_1" and ac["mol2"] == "ATP"
    assert ac["ipsae"] == pytest.approx(np.mean([0.8, 0.5, 1.0 / (1.0 + 1.5**2)]), abs=1e-6)
    assert ac["ipsae_source"] == "ipsae12"
    assert ac["n0_12"] == 3 and ac["n_scored_contact12"] == 3
    assert ac["iPAE12"] == pytest.approx(2.0) and ac["d0_12"] == pytest.approx(2.0)
    assert ac["pae_cutoff12"] == "none" and ac["pae_cutoff21"] == 10.0
    assert ac["iptm"] == pytest.approx(0.8)
    assert ac["native_iptm12"] is None and ac["native_iptm21"] is None
    assert "pDockQ" not in ac and "pDockQ2" not in ac and "LIS" not in ac

    # Virtual molecule grouping preserves baseline rows and appends A+B vs C+D
    grouped = compute_ipsae2(
        str(pdb),
        str(pae_json),
        confidence_path=str(summary_json),
        groups=[["A", "B"], ["C", "D"]],
    )
    assert len(grouped) == len(rows) + 1
    g = grouped[-1]
    assert (g["chn1"], g["chn2"]) == ("A+B", "C+D")
    assert (g["type1"], g["type2"]) == ("prot+prot", "lig+ion")
    assert (g["mol1"], g["mol2"]) == ("AA_1+AA_1", "ATP+MG")
    assert g["n0_12"] == 4 and g["d0_12"] == pytest.approx(2.0)

    # Boltz NPZ PAE + reversed pair_chains_iptm
    pae_npz = tmp_path / "pae_model_0.npz"
    np.savez(pae_npz, pae=np.asarray(_IPSAE2_PAE, dtype=np.float32))
    boltz_conf = tmp_path / "confidence_model_0.json"
    boltz_conf.write_text(
        json.dumps({"pair_chains_iptm": {"0": {"2": 0.2}, "2": {"0": 0.9}}})
    )
    boltz_rows = compute_ipsae2(str(pdb), str(pae_npz), confidence_path=str(boltz_conf))
    boltz_ac = next(r for r in boltz_rows if r["chn1"] == "A" and r["chn2"] == "C")
    assert boltz_ac["iptm"] == pytest.approx(0.9)
    assert boltz_ac["native_iptm12"] == pytest.approx(0.9)
    assert boltz_ac["native_iptm21"] == pytest.approx(0.2)

    # Chai-1 standalone .npy PAE + (1, N, N) .npz confidence
    pae_npy = tmp_path / "pae.npy"
    np.save(pae_npy, np.asarray(_IPSAE2_PAE, dtype=np.float16))
    chai_npz = tmp_path / "scores.npz"
    iptm_3d = np.array(
        [
            [
                [0.0, 0.2, 0.85, 0.7],
                [0.2, 0.0, 0.1, 0.01],
                [0.75, 0.1, 0.0, 0.9],
                [0.7, 0.01, 0.9, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    np.savez(chai_npz, per_chain_pair_iptm=iptm_3d)
    chai_rows = compute_ipsae2(str(pdb), str(pae_npy), confidence_path=str(chai_npz))
    chai_ac = next(r for r in chai_rows if r["chn1"] == "A" and r["chn2"] == "C")
    assert chai_ac["iptm"] == pytest.approx(0.85, abs=1e-5)
    assert chai_ac["native_iptm12"] == pytest.approx(0.85, abs=1e-5)
    assert chai_ac["native_iptm21"] == pytest.approx(0.75, abs=1e-5)


def test_compute_ipsae2_colabfold_gz_and_legacy_metrics(tmp_path: Path):
    dimer_pdb = """\
ATOM      1 N    ALA A   1       0.000   0.000   0.000  1.00 85.00           N
ATOM      2 CA   ALA A   1       1.000   0.000   0.000  1.00 85.00           C
ATOM      3 C    ALA A   1       1.000   1.000   0.000  1.00 85.00           C
ATOM      4 N    ALA B   1       2.000   0.000   0.000  1.00 90.00           N
ATOM      5 CA   ALA B   1       3.000   0.000   0.000  1.00 90.00           C
ATOM      6 C    ALA B   1       3.000   1.000   0.000  1.00 90.00           C
END
"""
    pdb_gz = tmp_path / "dimer.pdb.gz"
    json_gz = tmp_path / "scores.json.gz"
    with gzip.open(pdb_gz, "wt", encoding="utf-8") as f:
        f.write(dimer_pdb)
    with gzip.open(json_gz, "wt", encoding="utf-8") as f:
        json.dump({"pae": [[0.0, 2.0], [3.0, 0.0]], "iptm": 0.5, "plddt": [0.85, 0.90]}, f)

    rows = compute_ipsae2(str(pdb_gz), str(json_gz), include_legacy_metrics=True)
    assert len(rows) == 1
    r = rows[0]
    assert r["iptm"] == pytest.approx(0.5)
    assert r["ipsae"] == pytest.approx(0.5)
    assert r["pDockQ"] is not None and r["pDockQ"] > 0.0
    assert r["pDockQ2"] is not None and r["pDockQ2"] > 0.0
    assert r["LIS"] == pytest.approx(0.8)


def test_compute_ipsae2_from_arrays_2d_and_validation():
    coords = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float64)
    pae_2d = np.array([[0.0, 1.0, 3.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
    rows_2d = compute_ipsae2_from_arrays(
        coords,
        ["A", "B", "B"],
        ["prot", "prot", "prot"],
        pae_2d,
        resnames=["ALA", "TPO", "TPO"],
        resnums=["1", "7", "7"],
        atom_names=["CA", "P", "O1P"],
        include_legacy_metrics=True,
        plddt=np.array([90.0, 85.0, 85.0], dtype=np.float64),
    )
    rows_1d = compute_ipsae2_from_arrays(
        coords,
        ["A", "B", "B"],
        ["prot", "prot", "prot"],
        pae_2d.ravel(),
        resnames=["ALA", "TPO", "TPO"],
        resnums=["1", "7", "7"],
        atom_names=["CA", "P", "O1P"],
        include_legacy_metrics=True,
        plddt=np.array([90.0, 85.0, 85.0], dtype=np.float64),
    )
    assert rows_2d[0]["n0_12"] == 1
    assert rows_2d[0]["ipsae12"] == pytest.approx(rows_1d[0]["ipsae12"], rel=1e-12)
    assert rows_2d[0]["pDockQ"] is not None

    # Non-protein pair returns None for pDockQ/pDockQ2 when include_legacy_metrics=True
    lig_rows = compute_ipsae2_from_arrays(
        coords[:2],
        ["A", "L"],
        ["protein", "ligand"],
        np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64),
        include_legacy_metrics=True,
    )
    assert lig_rows[0]["pDockQ"] is None and lig_rows[0]["pDockQ2"] is None
    assert lig_rows[0]["LIS"] is not None

    with pytest.raises(ValueError):
        compute_ipsae2_from_arrays(
            coords, ["A", "B"], ["prot", "prot", "prot"], pae_2d
        )

    # Non-finite coordinates rejected cleanly
    bad_coords = coords[:2].copy()
    bad_coords[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_ipsae2_from_arrays(
            bad_coords,
            ["A", "B"],
            ["prot", "prot"],
            np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64),
        )


def test_compute_ipsae2_d0_scaling_and_overrides():
    # 50 protein residues in chain A, 50 in chain B -> length-dependent d0 > 2.0 A
    n_per_chain = 50
    coords_a = np.column_stack([np.linspace(0.0, 2.0, n_per_chain), np.zeros(n_per_chain), np.zeros(n_per_chain)])
    coords_b = np.column_stack([np.linspace(0.0, 2.0, n_per_chain), np.full(n_per_chain, 2.0), np.zeros(n_per_chain)])
    coords = np.vstack([coords_a, coords_b])
    chains = ["A"] * n_per_chain + ["B"] * n_per_chain
    types = ["prot"] * (2 * n_per_chain)
    pae = np.full((2 * n_per_chain, 2 * n_per_chain), 4.0, dtype=np.float64)

    rows = compute_ipsae2_from_arrays(coords, chains, types, pae)
    expected_d0 = 1.24 * np.cbrt(50.0 - 15.0) - 1.8
    assert rows[0]["d0_12"] == pytest.approx(expected_d0, abs=1e-6)
    assert rows[0]["ipsae"] == pytest.approx(1.0 / (1.0 + (4.0 / expected_d0) ** 2), abs=1e-6)

    fixed = compute_ipsae2_from_arrays(coords, chains, types, pae, protein_fixed_d0=4.0)
    assert fixed[0]["d0_12"] == pytest.approx(4.0)
    assert fixed[0]["ipsae"] == pytest.approx(0.5, abs=1e-6)

    small_rows = compute_ipsae2_from_arrays(
        np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64),
        ["A", "B"],
        ["prot", "prot"],
        np.array([[0.0, 2.0], [3.0, 0.0]], dtype=np.float64),
        protein_min_d0=1.0,
    )
    assert small_rows[0]["d0_12"] == pytest.approx(1.0)
    assert small_rows[0]["ipsae12"] == pytest.approx(0.2, abs=1e-6)


def test_compute_ipsae_non_contiguous_and_strided_arrays():
    """F-contiguous and strided coords/PAE/pLDDT match C-contiguous inputs."""
    coords = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    chains = ["A", "A", "B", "B"]
    types = ["prot", "prot", "prot", "prot"]
    pae_2d = np.array(
        [
            [0.0, 1.0, 2.0, 5.0],
            [1.0, 0.0, 3.0, 4.0],
            [2.5, 3.5, 0.0, 1.0],
            [6.0, 4.5, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    plddt = np.array([90.0, 85.0, 80.0, 75.0], dtype=np.float64)

    expected = compute_ipsae2_from_arrays(coords, chains, types, pae_2d, plddt=plddt)

    # F-contiguous coords & PAE + strided plddt
    got_f = compute_ipsae2_from_arrays(
        np.asfortranarray(coords),
        chains,
        types,
        np.asfortranarray(pae_2d),
        plddt=np.repeat(plddt, 2)[::2],
    )
    assert got_f[0]["ipsae12"] == pytest.approx(expected[0]["ipsae12"], abs=1e-12)
    assert got_f[0]["ipsae21"] == pytest.approx(expected[0]["ipsae21"], abs=1e-12)

    # Strided 1D PAE
    pae_1d_strided = np.repeat(pae_2d.ravel(), 2)[::2]
    got_1d = compute_ipsae2_from_arrays(coords, chains, types, pae_1d_strided, plddt=plddt)
    assert got_1d[0]["ipsae12"] == pytest.approx(expected[0]["ipsae12"], abs=1e-12)
    assert got_1d[0]["ipsae21"] == pytest.approx(expected[0]["ipsae21"], abs=1e-12)

    # compute_ipsae_from_arrays with strided 1D plddt and pae
    expected_v1 = compute_ipsae_from_arrays(
        coords, chains, {"A": "protein", "B": "protein"}, plddt, pae_2d.ravel()
    )
    got_v1 = compute_ipsae_from_arrays(
        np.asfortranarray(coords),
        chains,
        {"A": "protein", "B": "protein"},
        np.repeat(plddt, 2)[::2],
        pae_1d_strided,
    )
    assert got_v1["max_pairs"][0]["ipSAE"] == pytest.approx(
        expected_v1["max_pairs"][0]["ipSAE"], abs=1e-12
    )
