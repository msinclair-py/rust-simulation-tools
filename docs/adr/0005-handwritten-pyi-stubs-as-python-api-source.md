# Handwritten `.pyi` stubs as Python API source of truth

We maintain handwritten PEP 561 `.pyi` type stubs (plus `py.typed`) with full NumPy-style docstrings for the Python API, enforced by an automated pytest parity test that verifies every public class, method, and function exported by the compiled PyO3 extension is declared in the stubs. This gives Python users accurate `NDArray` type annotations and IDE help while letting `mkdocstrings-python` (Griffe) generate the API reference statically without compiling the Rust workspace.

## Considered Options

- `pyo3-stub-gen`: rejected because it lags behind `pyo3 = "0.30"` releases (coupling future PyO3 upgrades to a third-party macro crate) and requires adding `rlib` targets and stub annotations across all bindings.
- Experimental PyO3 introspection (`experimental-inspect` + `maturin --generate-stubs`): rejected because the feature is still experimental and produces less expressive NumPy array type annotations than handwritten stubs.
- Runtime introspection only (no `.pyi` stubs, docstrings only in Rust `///`): rejected because it omits static type annotations for IDEs and type checkers and forces every local or CI docs build to compile the Rust extension.
