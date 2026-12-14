# Pure-Rust SIMD, Dense Linear Algebra, and PyO3 Zero-Copy / GIL Patterns

> Research memo for [msinclair-py/rust-simulation-tools#126](https://github.com/msinclair-py/rust-simulation-tools/issues/126) (part of optimization map [#124](https://github.com/msinclair-py/rust-simulation-tools/issues/124)), grounding pure-Rust dense linear algebra, portable CPU SIMD, and PyO3 0.30 + `rust-numpy` 0.30 FFI patterns against primary sources and the current workspace.

---

## 1. Local Workspace Baseline & Constraints

Inspecting the repository (`Cargo.toml`, `crates/am1/Cargo.toml`, `crates/bindings/Cargo.toml`, `Cargo.lock`, `.github/workflows/build.yml`) establishes the concrete constraints:

- **Pinned dependency versions (`Cargo.lock`)**:
  - `nalgebra = "0.35.0"` (`crates/am1/Cargo.toml`: `nalgebra = "0.35"`)
  - `pyo3 = "0.30.1"` (`crates/bindings/Cargo.toml`: `pyo3 = { version = "0.30", features = ["extension-module"] }`)
  - `numpy = "0.30.0"` (`crates/bindings/Cargo.toml`: `numpy = "0.30"`)
  - `ndarray = "0.17.2"` (`crates/bindings/Cargo.toml`: `ndarray = "0.17"`)
  - `rayon = "1.12.0"` (`crates/bindings/Cargo.toml`: `rayon = "1.11.0"`)
  - `wide = "1.7.1"` (already present transitively via `simba 0.10.2` -> `nalgebra 0.35.0`)
- **Rust toolchain & MSRV**: Workspace crates use `edition = "2021"` with no explicit `rust-version` MSRV. CI installs `dtolnay/rust-toolchain@stable` (`.github/workflows/build.yml`), and the local toolchain is `rustc 1.100.1`.
- **Distributed wheel targets (`.github/workflows/build.yml`)**:
  - Linux `x86_64` via `PyO3/maturin-action@v1` (`manylinux: auto`, baseline SSE2 target — **no** `-C target-cpu=native`).
  - macOS `aarch64` on `macos-latest` (NEON is baseline on `aarch64`).
- **Scope guardrails (#124)**: Pure-Rust crates only (no OpenBLAS, MKL, LAPACK, or FFTW system libraries); preserve existing public Rust/Python APIs and numerical agreement by default.

---

## 2. Dense Linear Algebra for `rst-am1`: `faer` vs `nalgebra`

### 2.1 Current Hot Paths in `crates/am1/src/scf.rs`

Inspecting `crates/am1/src/scf.rs` reveals four dense-matrix hot spots in the RHF SCF loop (typically $N \approx 50\text{–}500$ valence basis orbitals for drug-like ligands and small peptides):

1. **Symmetric eigendecomposition per SCF iteration (`scf.rs:156-158`)**: Calls `symmetrize(&fock)` followed by `nalgebra::SymmetricEigen::new(f_sym)` and `sort_eigenvectors(...)` every iteration.
2. **DIIS commutator (`scf.rs:126`)**: Computes `let error = &fock * &density - &density * &fock;` — two full $N \times N$ dense matrix multiplications per iteration.
3. **Density matrix construction (`scf.rs:232-244`)**: `build_density` computes $P = 2 C_{\text{occ}} C_{\text{occ}}^T$ via a naive triple-nested scalar loop ($O(N^2 N_{\text{occ}})$) rather than a blocked GEMM/SYRK.
4. **Redundant final eigensolve (`scf.rs:193-195`)**: Re-symmetrizes and re-diagonalizes `fock_final` after SCF convergence even though orbital energies could be reused or computed once cleanly.
5. **Public API surface (`scf.rs:64`)**: `Am1Result` exposes `pub density: DMatrix<f64>`.

### 2.2 Algorithmic & Performance Comparison

| Dimension | `nalgebra` (`0.35.0`) | `faer` (`0.24`–`0.26`) |
| :--- | :--- | :--- |
| **Target domain** | Small/fixed-size geometry & graphics (`SMatrix`), general dynamic matrices (`DMatrix`) ([docs.rs/nalgebra](https://docs.rs/nalgebra/latest/nalgebra/linalg/index.html)) | Medium-to-large heap-allocated dense & sparse linear algebra ([docs.rs/faer](https://docs.rs/faer/)) |
| **Symmetric EVD algorithm** | Unblocked Householder tridiagonalization (`SymmetricTridiagonal`) + implicit Wilkinson-shift QR (`symmetric_eigen.rs`) ([dimforge/nalgebra](https://github.com/dimforge/nalgebra/blob/main/src/linalg/symmetric_eigen.rs)) | Cache-blocked Householder tridiagonalization (`tridiag_in_place`) + iterative symmetric tridiagonal QR solver ([sarah-ek/faer-rs](https://github.com/sarah-ek/faer-rs)) |
| **GEMM & SIMD backend** | Relies on unblocked/scalar paths or `matrixmultiply` without runtime AVX-512/AMX panel packing; primarily BLAS-1/2 in decompositions ([docs.rs/nalgebra](https://docs.rs/nalgebra/latest/nalgebra/linalg/index.html)) | Cache-blocked BLAS-3 panel packing with runtime-dispatched SIMD (`pulp`: SSE2, AVX2+FMA, AVX-512, NEON, Apple AMX) ([faer.veganb.tw/benchmarks](https://faer.veganb.tw/benchmarks/), [sarah-ek/faer-rs](https://github.com/sarah-ek/faer-rs)) |
| **Parallelism** | Single-threaded per decomposition | Built-in `Par::Seq` or `Par::Rayon(...)` via Rayon ([docs.rs/faer](https://docs.rs/faer/)) |
| **Pure Rust / Wheel portability** | Pure Rust; no native deps | Pure Rust; no native deps; runtime SIMD dispatch works cleanly in `manylinux x86_64` and `macos aarch64` wheels ([crates.io/crates/faer](https://crates.io/crates/faer)) |
| **MSRV** | Stable Rust | Rust **1.84.0** for `faer` `0.21`–`0.24+` ([crates.io/crates/faer](https://crates.io/crates/faer)) — well below our `rustc 1.100.1` |

**Why `nalgebra` stalls at $N \ge 100$**: Unblocked Householder tridiagonalization is dominated by BLAS-2 matrix-vector products, which become memory-bandwidth bound as $N$ exceeds L1/L2 cache ([docs.rs/nalgebra](https://docs.rs/nalgebra/latest/nalgebra/linalg/index.html), [faer.veganb.tw/benchmarks](https://faer.veganb.tw/benchmarks/)). By contrast, `faer` uses cache-blocked BLAS-3 panel updates and runtime-dispatched SIMD kernels, matching or approaching OpenBLAS/Eigen on medium-to-large dense matrices ($N \gtrsim 64\text{–}512$) in pure Rust ([faer.veganb.tw/benchmarks](https://faer.veganb.tw/benchmarks/)).

### 2.3 API Ergonomics & Migration Seam for `rst-am1`

In `faer`, symmetric eigendecomposition reads only one triangle via `Side::Lower` or `Side::Upper` ([docs.rs/faer](https://docs.rs/faer/)):

```rust
use faer::{Mat, Par, Side};

let evd = fock.as_ref().self_adjoint_eigen(Side::Lower, Par::Seq)?;
let evals = evd.S(); // diagonal eigenvalues
let evecs = evd.U(); // orthogonal eigenvectors
```

Key migration notes:
- **No full symmetrization pass needed** if the lower triangle of `fock` is authoritative (`Side::Lower`), though averaging $0.5(F + F^T)$ on the lower triangle is cheap if numerical symmetry drift occurs.
- **Density build becomes a single GEMM/SYRK**: Replacing the triple-nested scalar loop in `build_density` with `faer::linalg::matmul::matmul` (or `C_occ * C_occ.transpose()` scaled by `2.0`) moves $O(N^2 N_{\text{occ}})$ work onto cache-blocked SIMD kernels.
- **Public API preservation**: Keep `Am1Result.density: nalgebra::DMatrix<f64>` (converting `faer::Mat` -> `DMatrix` once after SCF converges) to avoid breaking the public Rust API, unless #129 decides to expose a neutral/flat type.
- **Small-molecule caveat**: For very small molecules ($N < 32$, e.g., water or methane), `faer` and `nalgebra` are close in single-threaded performance; `Par::Seq` should be used below a size threshold (e.g., $N < 128$) to avoid Rayon dispatch overhead.

### 2.4 Recommendation (`rst-am1`)

**Proceed to a validation prototype** swapping the internal SCF matrices (`fock`, `density`, `h_core`, DIIS commutator, `build_density`, and `self_adjoint_eigen`) in `rst-am1` to `faer` while benchmarking $N \in \{20, 60, 150, 300, 500\}$ orbitals against `nalgebra 0.35`. Also eliminate the naive `build_density` loop and redundant final eigensolve.

---

## 3. Portable CPU SIMD for `f64` Inner Loops

Our distributed wheels target `manylinux x86_64` (baseline SSE2) and `macos aarch64` (baseline NEON) **without** `-C target-cpu=native`. Any SIMD strategy must either dispatch at runtime on `x86_64` or accept being capped at 128-bit SSE2 (`2 × f64`) on `x86_64`.

### 3.1 Comparison of Pure-Rust SIMD Approaches

| Approach | Runtime Dispatch in Distributed Wheels? | `x86_64` Width Unlocked | `aarch64` Width | `f64` Math (`fma`, `sqrt`, `div`, masks) | Safety & Ergonomics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pulp`** (`0.21`–`0.23`, [sarah-ek/pulp](https://github.com/sarah-ek/pulp), [docs.rs/pulp](https://docs.rs/pulp/latest/pulp/trait.Simd.html)) | **Yes** (`Arch::new().dispatch(...)`) | SSE2 (2), AVX2+FMA (4), AVX-512 (8) | NEON (2) | Explicit trait methods: `mul_add_f64s`, `sqrt_f64s`, `div_f64s`, `less_than_f64s`, `select_f64s` ([docs.rs/pulp](https://docs.rs/pulp/latest/pulp/trait.Simd.html)) | Safe (`forbid(unsafe_code)` goal); verbose trait-method syntax; explicit `as_simd_f64s` head/tail loops |
| **`wide`** (`1.7.1`, [Lokathor/wide](https://github.com/Lokathor/wide)) | **No** — compile-time `#[cfg(target_feature)]` only ([Lokathor/wide](https://github.com/Lokathor/wide)) | Capped at SSE2 (emulates `f64x4` as 2× SSE2 ops in portable wheels) | NEON (2) | Operator overloading (`+`, `*`, `sqrt`, `mul_add`, `cmp_lt`, `blend`) | Safe & ergonomic, **but cannot unlock AVX2/FMA/AVX-512 in portable wheels** |
| **Runtime-dispatched `std::arch`** (`is_x86_feature_detected!` + `#[target_feature]`) | **Yes** (manual dispatch) | SSE2 (2), AVX2+FMA (4), AVX-512 (8) | NEON (2) | Full hardware intrinsics (`_mm256_fmadd_pd`, `_mm256_sqrt_pd`, `vsqrtq_f64`) | `unsafe` intrinsics; must maintain separate `x86_64` and `aarch64` code paths |
| **SoA + `multiversion` (or `#[target_feature]` clones) + LLVM autovectorization** ([crates.io/crates/multiversion](https://crates.io/crates/multiversion)) | **Yes** (`#[multiversion(targets("x86_64+avx2+fma", ...))]`) | SSE2 (2), AVX2+FMA (4), AVX-512 (8) | NEON (2) | Idiomatic scalar `a.mul_add(b, c)` and `x.sqrt()`; LLVM lowers to `vfmadd`/`vsqrtpd` when vectorized | Safe, idiomatic Rust; **fragile ("LLVM cliff")** — branches or subtle indexing can silently defeat vectorization |

### 3.2 Critical Findings for `rust-simulation-tools` Kernels

1. **Do NOT adopt `wide` for portable `x86_64` wheels**: Even though `wide 1.7.1` is already in `Cargo.lock` (via `simba`), `wide` selects instruction sets strictly at compile time ([Lokathor/wide](https://github.com/Lokathor/wide)). In a `manylinux` wheel built without `-C target-cpu=native`, `wide::f64x4` compiles to SSE2 emulation and will never execute AVX2, FMA, or AVX-512 on modern Linux x86_64 CPUs.
2. **SoA data layout is the prerequisite for every SIMD approach**: Current kernels operate on AoS `&[[f64; 3]]` coordinates. Strided loads (`coords[j][0]`, `coords[j][1]`, `coords[j][2]`) hinder both LLVM autovectorization and `pulp::Simd::as_simd_f64s`. Packing hot-loop neighbor/atom data into contiguous SoA slices (`xs: &[f64]`, `ys: &[f64]`, `zs: &[f64]`, `qs: &[f64]`, `radii: &[f64]`) is Step 1 regardless of whether the inner loop uses `multiversion` or `pulp`.
3. **`pulp` fits branchy/masked `f64` physics kernels best**:
   - **Nonbonded LJ/Coulomb & cutoff masking**: Needs `mul_add_f64s`, `div_f64s`, `sqrt_f64s`, `less_than_f64s`, and `select_f64s` (branchless cutoff masks) — all first-class methods on `pulp::Simd` ([docs.rs/pulp](https://docs.rs/pulp/latest/pulp/trait.Simd.html)).
   - **SASA sphere occlusion**: Inner loop tests `dx*dx + dy*dy + dz*dz < r2` across neighbor spheres or Fibonacci sphere points — maps cleanly to `pulp` SoA loops with early-out mask reduction or SoA + `multiversion`.
   - **GB Born radii (OBC/HCT)**: Contains piecewise overlap branches (`r + s_j > r_i`, `r - s_j < r_i`) and `ln`/`sqrt`; `pulp` handles the algebraic/masking portions deterministically, while `ln` remains scalar (or a polynomial approximation only if explicitly opted into per #124).
   - **Kabsch / distance matrices**: Straightforward dot products and $3 \times 3$ covariance accumulation — SoA + `multiversion` (or `pulp`) vectorizes cleanly.
   - **Bonus**: If `rst-am1` adopts `faer`, `pulp` is already in the workspace dependency graph (it is `faer`'s own SIMD backend) ([sarah-ek/faer-rs](https://github.com/sarah-ek/faer-rs)).

### 3.3 Recommendation (Portable SIMD)

1. **First**, refactor hot inner loops to **SoA** buffers (`xs`, `ys`, `zs`, …) and benchmark with LLVM autovectorization + runtime target multiversioning (`multiversion` or `#[target_feature]` dispatch).
2. **Second**, for kernels where LLVM fails to vectorize reliably (especially cutoff-masked LJ/Coulomb, SASA sphere occlusion, or GB Born radii), use **`pulp`** (`Arch::new().dispatch(...)` with `as_simd_f64s` / `mul_add_f64s` / `sqrt_f64s` / `less_than_f64s` / `select_f64s`).
3. **Avoid `wide`** for new `x86_64` hot loops and **avoid raw `std::arch`** unless a profiled kernel proves `pulp` leaves measurable performance on the table.

---

## 4. PyO3 0.30 + `rust-numpy` 0.30 Zero-Copy & GIL Release Patterns

### 4.1 Current Bottlenecks in `crates/bindings/src/`

Inspecting `crates/bindings/src/lib.rs`, `sasa.rs`, and `wrapping.rs` shows two systemic FFI overheads:

1. **Unconditional coordinate copying**: `array2_to_coords` (`lib.rs:84-89`) copies every `(n_atoms, 3)` `PyReadonlyArray2<f64>` into `Vec<[f64; 3]>`, and `array3_to_trajectory` (`lib.rs:56-68`) copies every `(n_frames, n_atoms, 3)` `PyReadonlyArray3<f64>` into `Vec<Vec<[f64; 3]>>` (`n_frames + 1` heap allocations).
2. **Zero GIL releases**: There are **0** calls to `py.detach` (or `py.allow_threads`) in `crates/bindings/src/`. Every Rayon-parallelized or long-running compute function (`rst-mm`, `rst-sasa`, `rst-mmpbsa`, `rst-core`, `rst-am1`) currently executes while holding the Python GIL.

### 4.2 Zero-Copy Input Borrowing (`PyReadonlyArray` -> `&[[f64; 3]]`)

`PyReadonlyArray::as_slice(&self) -> Result<&[T], NotContiguousError>` returns a safe, zero-copy immutable slice whenever the NumPy array is C-contiguous ([docs.rs/numpy](https://docs.rs/numpy/latest/numpy/borrow/struct.PyReadonlyArray.html)).

Because **Rust 1.88 stabilized `slice::as_chunks`** (`pub const fn as_chunks<const N: usize>(&self) -> (&[[T; N]], &[T])`, [Rust 1.88 release notes](https://blog.rust-lang.org/2025/06/26/Rust-1.88.0/)), a C-contiguous `(n_atoms, 3)` `PyReadonlyArray2<f64>` can be reinterpreted as `&[[f64; 3]]` with **zero copies and zero `unsafe`**, falling back to an owned `Vec<[f64; 3]>` via `Cow` only when the Python caller passes a strided/non-contiguous slice:

```rust
use std::borrow::Cow;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::PyResult;

pub(crate) fn borrow_coords<'a>(
    arr: &'a PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<Cow<'a, [[f64; 3]]>> {
    let view = arr.as_array();
    if view.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n_atoms, 3), got ({}, {})",
            view.shape()[0],
            view.shape()[1]
        )));
    }
    if let Ok(flat) = arr.as_slice() {
        let (chunks, rem) = flat.as_chunks::<3>();
        debug_assert!(rem.is_empty());
        return Ok(Cow::Borrowed(chunks));
    }
    // Fallback for non-contiguous / Fortran-order / sliced NumPy views
    let n = view.shape()[0];
    let owned: Vec<[f64; 3]> = (0..n)
        .map(|i| [view[[i, 0]], view[[i, 1]], view[[i, 2]]])
        .collect();
    Ok(Cow::Owned(owned))
}
```

For `(n_frames, n_atoms, 3)` trajectories (`PyReadonlyArray3<f64>`):
- The same `arr.as_slice()` + `flat.as_chunks::<3>()` pattern yields a single flat `Cow<'_, [[f64; 3]]>` of length `n_frames * n_atoms`, sliceable per frame as `&traj[f * n_atoms..(f + 1) * n_atoms]` with **0 copies and 0 per-frame allocations** (replacing `Vec<Vec<[f64; 3]>>`).

### 4.3 Releasing the GIL Safely Around Rayon (`py.detach`)

- **PyO3 0.30 API rename**: Starting in PyO3 0.30 (aligning with PEP 703 free-threading), `Python::allow_threads` was renamed to **`Python::detach`** (and `Python::with_gil` -> `Python::attach`) ([PyO3 Migration Guide](https://pyo3.rs/latest/migration.html)).
- **`Ungil` boundary**: Everything captured by `py.detach(|| { ... })` must implement `pyo3::marker::Ungil` ([PyO3 Parallelism Guide](https://pyo3.rs/latest/parallelism.html)). `Bound<'py, T>` and `PyReadonlyArray<'py, T, D>` do **not** implement `Ungil`; borrow slices (`&[f64]`, `&[[f64; 3]]`) or extract native Rust types *before* calling `py.detach`, then run Rayon (`par_iter`) inside `py.detach`.
- **Soundness caveat when borrowing NumPy slices across `py.detach` (`rust-numpy` Issue #497 / Discussion #363)**:
  - `&[f64]` implements `Ungil + Sync`, so borrowing `let coords = borrow_coords(&coordinates, "coordinates")?;` and passing `let slice: &[[f64; 3]] = &coords;` into `py.detach(|| compute(slice))` compiles cleanly.
  - **Strict soundness nuance**: Because the GIL is released inside `py.detach`, another Python thread *could* concurrently mutate the underlying NumPy buffer if Python code shares that array mutably across threads, which would violate Rust's aliasing rules ([PyO3/rust-numpy#497](https://github.com/PyO3/rust-numpy/issues/497), [PyO3/rust-numpy#363](https://github.com/PyO3/rust-numpy/discussions/363)).
  - **Ecosystem practice**: This matches NumPy's own C-extension GIL-release contract (NumPy ufuncs and SciPy routines release the GIL while reading input buffers under the assumption that callers do not concurrently mutate inputs from another thread). If any binding needs airtight immunity against concurrent Python mutation, copying into an owned `Vec` before `py.detach` is the only strictly sound alternative; otherwise, borrowing via `PyReadonlyArray` + `py.detach` is the standard zero-copy pattern.

### 4.4 Writing Output NumPy Arrays Without Extra Copies

`rust-numpy` distinguishes between **zero-copy ownership transfer** and **copying** ([docs.rs/numpy](https://docs.rs/numpy/latest/numpy/array/struct.PyArray.html), [IntoPyArray](https://docs.rs/numpy/latest/numpy/convert/trait.IntoPyArray.html)):

| Method | Memory Behavior | Best Use Case |
| :--- | :--- | :--- |
| **`PyArray1::from_vec(py, vec)`** / **`PyArray::from_owned_array(py, arr)`** / **`vec.into_pyarray(py)`** | **Zero-copy ownership transfer**: Python wraps the existing Rust heap buffer via a base capsule (caveat: Python `arr.resize()` fails because NumPy cannot realloc Rust's allocator) ([docs.rs/numpy](https://docs.rs/numpy/latest/numpy/array/struct.PyArray.html)) | **Preferred default** with `py.detach`: compute into an owned `Vec<f64>` or `ndarray::ArrayD<f64>` inside `py.detach`, then wrap zero-copy after reattaching. |
| **`PyArray::zeros(py, dims, false)`** / **`PyArray::new(py, dims, false)`** + `as_slice_mut()` | Allocates directly on NumPy's heap (supports Python `.resize()`), zero extra copy if written in-place | Good when returning an array that callers might resize, or when writing directly while holding the GIL. Avoid holding raw `&mut [T]` across `py.detach` unless the array is freshly created and unexposed to Python. |
| **`PyArray::from_slice(py, slice)`** / **`ToPyArray::to_pyarray(py)`** | Allocates on NumPy's heap and **copies** | Use only when borrowing data that must stay owned by Rust (e.g., cached fields on `PyTopology` like `self.inner.charges`). |

**Concrete quick win in `crates/bindings/src/lib.rs`**: `coords_to_array2` (`lib.rs:105-107`) currently clones via `Array2::from(coords.to_vec())`. When a Rust kernel already returns `Vec<[f64; 3]>` (or flat `Vec<f64>` of length `3 * N`), converting directly via `Array2::from_shape_vec((n, 3), flat_vec)` + `PyArray::from_owned_array(py, arr)` eliminates the intermediate copy completely.

---

## 5. Summary of Actionable Decisions for Downstream Audit Tickets

- **For #129 (`am1` + `antechamber` + `tleap`)**: Prototype `faer` (`0.24+`, MSRV 1.84, pure Rust) in `rst-am1` for `self_adjoint_eigen(Side::Lower, ...)`, DIIS commutator GEMM, and `build_density` GEMM/SYRK; remove the redundant final eigensolve. Preserve `Am1Result.density: DMatrix<f64>` at the boundary unless a breaking change is explicitly approved.
- **For #127 & #128 (`core`, `sasa`, `mm`, `mmpbsa`, `minimize`)**: Move hot-loop inner kernels from AoS `&[[f64; 3]]` to SoA slices first. Use `multiversion` + autovectorization for simple arithmetic loops and **`pulp`** for masked/branchy `f64` kernels (`mul_add_f64s`, `sqrt_f64s`, `less_than_f64s`, `select_f64s`) so distributed `manylinux x86_64` wheels unlock AVX2/FMA/AVX-512 at runtime. Do **not** use `wide` for portable `x86_64` SIMD.
- **For #131 (`bindings`)**:
  1. Replace `array2_to_coords` / `array3_to_trajectory` copies with zero-copy `Cow<'_, [[f64; 3]]>` using `PyReadonlyArray::as_slice()` + `slice::as_chunks::<3>()` (Rust 1.88+).
  2. Wrap all Rayon-parallel and compute-heavy Rust calls in PyO3 0.30's **`py.detach(|| ...)`**, documenting the standard NumPy read-only concurrency contract.
  3. Compute outputs into owned `Vec`/`Array` inside `py.detach` and transfer zero-copy to Python with `PyArray::from_owned_array` / `PyArray1::from_vec` / `into_pyarray`.
