# ipSAE2 coexists beside v1 ipSAE with DunbrackLab/IPSAE2 as its oracle

`rst-ipsae` exposes `compute_ipsae2` and `compute_ipsae2_from_arrays` alongside the existing v1 `compute_ipsae` / `compute_ipsae_from_arrays` rather than modifying v1 in place. The two versions have incompatible defaults (`pae_cutoff` of 10.0 Å vs 12.0 Å), tokenization models (heavy-atom tokens for ligands, ions, and modified residues vs polymer `CA`/`C1'` only), and output schemas (flat unordered pair records with directional scores — with legacy `pDockQ`/`pDockQ2`/`LIS` omitted by default and available only via explicit opt-in — vs `directed_pairs`/`max_pairs` always emitting `pDockQ`/`pDockQ2`/`LIS`), so keeping them separate preserves backwards compatibility without overloading v1 with mode flags.

`DunbrackLab/IPSAE2` is the numerical reference oracle for `compute_ipsae2`: formulas, type-specific $d_0$ scaling and floors, directional hierarchy selection, modified-residue counting, and virtual molecule grouping must match the upstream Python implementation within floating-point tolerance (`1e-6`) on shared fixtures.

## Considered Options

- Add a `version` or `mode` flag to `compute_ipsae`: rejected because inputs (predictor confidence files, virtual molecule groups), defaults, and return schemas diverge enough that a single signature would be confusing and error-prone.
- Create a separate `crates/ipsae2` crate: rejected because both versions share structure parsing, PAE/TM math, and Python bindings registration.
