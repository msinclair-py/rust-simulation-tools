from pathlib import Path

import numpy as np
import pytest

from rust_simulation_tools import compute_ipsae, compute_ipsae_from_arrays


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
