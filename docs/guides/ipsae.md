# ipSAE Interface Scoring

Evaluate predicted biomolecular complexes from AlphaFold-Multimer, AlphaFold3, Boltz, or Chai using `ipSAE` (interface predicted Score from Aligned Errors) alongside `pDockQ`, `pDockQ2`, `LIS`, and `ipTM` — directly from PDB/mmCIF files or pre-parsed NumPy arrays.

!!! important "Unit & scale conventions"
    - **Coordinates, `pae`, `pdockq_cutoff`, and `pae_cutoff`:** Å
    - **`plddt`:** 0–100 confidence scale. If your structure predictor outputs pLDDT on a 0–1 scale (such as Boltz), multiply by `100.0` before calling `compute_ipsae` or `compute_ipsae_from_arrays`.
    - **`pae` layout:** Contiguous 1D row-major array of shape `(n_res * n_res,)` in Å (call `.ravel()` or `.flatten()` on an `(N, N)` matrix).

---

## Metrics Overview

Both `compute_ipsae` and `compute_ipsae_from_arrays` return a dictionary with two keys:

- **`"directed_pairs"`** — Scores for every ordered chain pair (`A -> B` and `B -> A`), useful for asymmetric interfaces such as a small peptide binding a larger receptor.
- **`"max_pairs"`** — One entry per unordered chain pair, keeping the direction with the highest `ipSAE`.

Each pair entry contains:

| Key | Description |
| :--- | :--- |
| `chain1`, `chain2` | Chain identifiers (`str`) |
| `ipSAE` | Interface predicted Score from Aligned Errors (focuses on low-PAE interface residues) |
| `pDockQ` | Predicted DockQ score based on interface Cα/C1' contacts within `pdockq_cutoff` (default `8.0` Å) and pLDDT |
| `pDockQ2` | PAE-weighted extension of pDockQ for multimer interfaces |
| `LIS` | Local Interaction Score over residue pairs with PAE below `pae_cutoff` (default `12.0` Å) |
| `ipTM` | Interface predicted TM-score |

---

## Scoring a Predicted Structure File

Use `compute_ipsae` when you have a predicted `.pdb` or `.cif` / `.mmcif` structure on disk together with its per-residue `plddt` and `pae` arrays:

```python
import numpy as np
from rust_simulation_tools import compute_ipsae

# Load per-residue pLDDT (0-100 scale) and flattened row-major PAE (Å)
conf = np.load("confidences.npz")
plddt = np.ascontiguousarray(conf["plddt"] * 100.0, dtype=np.float64)  # if 0-1 scale
pae = np.ascontiguousarray(np.load("pae.npz")["pae"].ravel(), dtype=np.float64)

results = compute_ipsae(
    "predicted_complex.cif",
    plddt,
    pae,
    pdockq_cutoff=8.0,  # Å
    pae_cutoff=12.0,    # Å
)

print("=== Directed pairs ===")
for pair in results["directed_pairs"]:
    print(
        f"  {pair['chain1']} -> {pair['chain2']}: "
        f"ipSAE={pair['ipSAE']:.3f}  "
        f"pDockQ={pair['pDockQ']:.3f}  "
        f"pDockQ2={pair['pDockQ2']:.3f}  "
        f"LIS={pair['LIS']:.3f}  "
        f"ipTM={pair['ipTM']:.3f}"
    )

print("\n=== Max (undirected) pairs ===")
for pair in results["max_pairs"]:
    print(f"  {pair['chain1']}-{pair['chain2']}: ipSAE={pair['ipSAE']:.3f}")
```

`compute_ipsae` automatically parses protein and nucleic acid chains from the PDB/mmCIF file, extracts representative residue coordinates (Cα for protein, C1' for nucleic acids), and excludes water and ion residues.

---

## Scoring from Pre-Parsed NumPy Arrays

When coordinates and chain metadata are already in memory (for example, inside a prediction post-processing pipeline or parsed via another library), use `compute_ipsae_from_arrays` to avoid file I/O. Supply representative coordinates (`(n_res, 3)` in **Å**), per-residue chain IDs, and `chain_types` mapping each chain ID to `"protein"` or `"nucleic_acid"`:

```python
import numpy as np
from rust_simulation_tools import compute_ipsae_from_arrays

# Representative residue coordinates (CA for protein, C1' for nucleic acid) in Å
coords = np.array(
    [
        [0.0, 0.0, 0.0],
        [3.8, 0.0, 0.0],
        [7.6, 0.0, 0.0],
        [8.5, 4.0, 0.0],
        [12.3, 4.0, 0.0],
        [16.1, 4.0, 0.0],
    ],
    dtype=np.float64,
)
chains = ["A", "A", "A", "B", "B", "B"]
chain_types = {"A": "protein", "B": "protein"}  # or "nucleic_acid"

plddt = np.array([92.0, 88.0, 84.0, 79.0, 75.0, 71.0], dtype=np.float64)
pae = np.full(len(plddt) ** 2, 4.5, dtype=np.float64)  # flat row-major PAE in Å

results = compute_ipsae_from_arrays(
    coords,
    chains,
    chain_types,
    plddt,
    pae,
    pdockq_cutoff=8.0,
    pae_cutoff=12.0,
)

for pair in results["max_pairs"]:
    print(
        f"{pair['chain1']}-{pair['chain2']}: "
        f"ipSAE={pair['ipSAE']:.3f}, pDockQ={pair['pDockQ']:.3f}, LIS={pair['LIS']:.3f}"
    )
```

---

## Batch Screening Predicted Complexes

Because `compute_ipsae` runs natively in Rust with minimal overhead, you can rank hundreds or thousands of predicted binder designs in a tight Python loop:

```python
from pathlib import Path
import numpy as np
from rust_simulation_tools import compute_ipsae

ranked = []
for model_cif in sorted(Path("predictions").glob("*/model.cif")):
    run_dir = model_cif.parent
    plddt = np.ascontiguousarray(np.load(run_dir / "plddt.npy"), dtype=np.float64)
    pae = np.ascontiguousarray(np.load(run_dir / "pae.npy").ravel(), dtype=np.float64)

    scores = compute_ipsae(str(model_cif), plddt, pae)
    if scores["max_pairs"]:
        best_pair = max(scores["max_pairs"], key=lambda p: p["ipSAE"])
        ranked.append((best_pair["ipSAE"], best_pair["LIS"], run_dir.name))

for ipsae, lis, name in sorted(ranked, reverse=True)[:10]:
    print(f"{name:<24} ipSAE={ipsae:.3f}  LIS={lis:.3f}")
```

---

## Related Documentation

- **[ipSAE API Reference](../api/ipsae.md)** — Full signatures and error conditions for `compute_ipsae` and `compute_ipsae_from_arrays`.
- **[Concepts & Glossary](../glossary.md)** — Canonical domain terminology across `rust-simulation-tools`.
