# Documentation Site Options for `rust-simulation-tools`

> Research memo grounding static site generators, PyO3 API reference extraction, Rustdoc publishing, and hosting/versioning options against primary sources and the current `rust-simulation-tools` repository layout.

---

## 1. Repository Context: What We Are Documenting

Inspecting the repository establishes the concrete constraints any documentation stack must satisfy:

- **Workspace architecture (`Cargo.toml`, `README.md`)**: Pure-Rust Cargo workspace (`resolver = "2"`) with 10 member crates — 9 domain crates (`rst-core`, `rst-mm`, `rst-sasa`, `rst-am1`, `rst-antechamber`, `rst-tleap`, `rst-minimize`, `rst-mmpbsa`, `rst-ipsae`) plus `crates/bindings` (`rst-bindings`). None of the Rust crates are currently published to `crates.io`; CI only publishes Python wheels and sdists to PyPI.
- **Python packaging (`pyproject.toml`, `crates/bindings/Cargo.toml`)**:
  - Built with `maturin>=1.0,<2.0` (`manifest-path = "crates/bindings/Cargo.toml"`, `module-name = "rust_simulation_tools"`, `features = ["pyo3/extension-module"]`).
  - Uses `pyo3 = "0.30"` and `numpy = "0.30"`, producing a pure `cdylib` extension module (`crate-type = ["cdylib"]`).
  - **No pure-Python package directory** (`python/` or `src/`) and **no `.pyi` type stub files** currently exist.
  - Supports Python 3.11–3.15 (with `numpy>=2.0` / `>=2.5`).
- **Python API surface (`crates/bindings/src/`)**:
  - Flat single top-level module `rust_simulation_tools` exporting **24 `#[pyclass]` types** and **31 `#[pyfunction]` functions** (21 in `lib.rs`, 8 in `sasa.rs`, 2 in `wrapping.rs`).
  - Docstrings in `crates/bindings/src/*.rs` are currently sparse and mixed (~296 `///` lines across ~3,000+ lines): some are one-line summaries and some use Rustdoc-style `# Arguments` / `# Returns` headings (e.g. `parameterize_ligand`, `compute_am1_charges`) rather than Google- or NumPy-style Python docstrings.
- **Existing Markdown documentation**:
  - `README.md` (overview, walkthroughs, validation parity summary with 6 SVG plots), `GLOSSARY.md`, `docs/adr/0001..0003`, `docs/validation/README.md`, runnable scripts in `examples/`, and agent guides in `skills/`.
- **CI/CD & Branching (`.github/workflows/build.yml`, `.github/workflows/release-please.yml`, `release-please-config.json`)**:
  - `develop` is the integration branch; `main` receives periodic release merges (`--merge`).
  - On push to `main`, `googleapis/release-please-action@v5` creates/updates a release PR and, on merge, creates a `v*` Git tag and invokes `build.yml` with `publish_release: true` and `release_tag`.
  - CI runs on `ubuntu-latest` and `macos-latest` using `actions/setup-python@v7`, `dtolnay/rust-toolchain@stable`, `actions/cache@v6`, `pip` + `maturin`, and `PyO3/maturin-action@v1`. `uv.lock` is tracked in `release-please-config.json`.

---

## 2. Static Site Generators for Python + Rust (PyO3/Maturin) Packages

### 2.1 Material for MkDocs & Zensical + `mkdocstrings-python`

#### Current Maintenance Status (Critical 2025–2026 Ecosystem Shift)
- **Material for MkDocs is in maintenance mode**: In November 2025, maintainer Martin Donath (`squidfunk`) moved Material for MkDocs into maintenance mode ([Material for MkDocs](https://squidfunk.github.io/mkdocs-material/), [squidfunk/mkdocs-material](https://github.com/squidfunk/mkdocs-material)). Version `9.7.0` merged all previously Insiders-only features into the MIT-licensed open-source release, GitHub Discussions were locked to read-only, and no new features are planned — only critical bug and security fixes through its support window (extended through mid-2027) ([squidfunk/mkdocs-material](https://github.com/squidfunk/mkdocs-material)).
- **Underlying MkDocs 1.x / 2.0**: MkDocs 1.x development has stalled while MkDocs 2.0 introduces breaking architectural changes incompatible with legacy plugins and theme overrides ([mkdocs/mkdocs](https://github.com/mkdocs/mkdocs)).
- **Zensical is the official successor**: Built by the same team (`squidfunk`) from the ground up to replace Python-based MkDocs ([Zensical](https://zensical.org/), [zensical/zensical](https://github.com/zensical/zensical)). It natively reads both its own `zensical.toml` and legacy `mkdocs.yml` configurations, preserves Material-style layouts and Python-Markdown authoring, and reached `0.1` stable milestones in 2026 ([Zensical Docs](https://zensical.org/docs/)).
- **`mkdocstrings` compatibility with Zensical**: `mkdocstrings` is officially listed as a supported plugin in Zensical, and `mkdocstrings` author Timothée Mazzucotelli joined the Zensical team to integrate API reference generation directly into Zensical's pipeline ([Zensical Docs](https://zensical.org/docs/), [mkdocstrings](https://mkdocstrings.github.io/)). Both `mkdocs.yml` (`plugins: [mkdocstrings]`) and `zensical.toml` (`[[project.plugins]]`) configurations are supported ([Zensical Docs](https://zensical.org/docs/)).

#### Strengths & Trade-offs for `rust-simulation-tools`
- **Markdown-native**: Existing `README.md`, `GLOSSARY.md`, `docs/adr/*.md`, and `docs/validation/README.md` (with SVGs) drop in with minimal syntax friction.
- **Fast builds & clean UX**: Zensical eliminates Python-based MkDocs build bottlenecks while keeping the familiar Material aesthetic, search, code tabs, and admonitions ([Zensical Docs](https://zensical.org/docs/)).
- **Risk**: Zensical is newer (`0.1.x` era) and multi-versioning currently relies on a transitional `squidfunk/mike` fork rather than native built-in versioning ([Zensical Docs](https://zensical.org/docs/), [squidfunk/mike](https://github.com/squidfunk/mike)).

---

### 2.2 Sphinx (MyST-Parser + Furo or PyData Sphinx Theme)

- **Core engine**: Sphinx is the long-standing Python documentation standard with mature cross-referencing (intersphinx to NumPy/Python), mathematical rendering, and domain-specific directives ([Sphinx](https://www.sphinx-doc.org/en/master/)).
- **Markdown authoring via MyST-Parser**: `myst-parser` allows authoring pages in Markdown (`.md`) alongside `.rst` ([MyST-Parser](https://myst-parser.readthedocs.io/en/latest/)). However, `sphinx.ext.autodoc` natively outputs reStructuredText, so Markdown pages must either wrap directives in ```` ```{eval-rst} ```` blocks ([MyST-Parser](https://myst-parser.readthedocs.io/en/latest/)) or adopt `sphinx-autodoc2` for native Markdown API generation ([sphinx-autodoc2](https://sphinx-autodoc2.readthedocs.io/en/latest/)).
- **Docstring parsing via Napoleon**: `sphinx.ext.napoleon` is built into Sphinx and preprocesses Google- and NumPy-style docstrings into reStructuredText before `autodoc` renders them ([sphinx.ext.napoleon](https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html)).
- **Theme choices**:
  - **Furo** (`html_theme = "furo"`): Minimalist, clean, built-in light/dark mode, lightweight sidebar — well suited to single-package libraries ([Furo](https://pradyunsg.me/furo/)).
  - **PyData Sphinx Theme** (`html_theme = "pydata_sphinx_theme"`): Scientific-Python standard (used by NumPy, SciPy, Pandas) with top-level navbar sections, secondary sidebars, and a built-in JSON-driven version switcher (`version-switcher`) ([PyData Sphinx Theme](https://pydata-sphinx-theme.readthedocs.io/en/stable/)).

#### Strengths & Trade-offs for `rust-simulation-tools`
- **Battle-tested for scientific Python + compiled extensions**: Native intersphinx linking to `numpy` and `python`, LaTeX math (useful for MM-PBSA/GBSA, PME, and ipSAE equations), and mature `autodoc` live-import of `.so` extensions.
- **Higher configuration/authoring overhead**: `conf.py`, rST/MyST bridge (`eval-rst`), and heavier build configuration compared to Zensical/MkDocs.

---

### 2.3 Rust Crate Documentation (`rustdoc` / `cargo doc`)

There are two primary-source ways to publish Rust API docs for the 9 domain crates (`rst-core`, `rst-mm`, `rst-sasa`, `rst-am1`, `rst-antechamber`, `rst-tleap`, `rst-minimize`, `rst-mmpbsa`, `rst-ipsae`):

1. **Co-host `target/doc` inside the main static site (e.g., `/rust/` subpath)**:
   - `cargo doc --no-deps --workspace --exclude rst-bindings` generates a completely self-contained static HTML/CSS/JS site (including client-side search across all workspace crates) in `target/doc` ([cargo doc](https://doc.rust-lang.org/cargo/commands/cargo-doc.html), [rustdoc](https://doc.rust-lang.org/rustdoc/)).
   - Excluding `rst-bindings` avoids linking `libpython` (matching the existing `rust-tests` job in `.github/workflows/build.yml`).
   - Copying `target/doc` into `<site-output>/rust/` (plus a small redirect or landing `index.html`, since `cargo doc` does not create a root `target/doc/index.html`) publishes unified workspace Rust docs immediately — **no `crates.io` publication required**, and versioned automatically alongside the Python docs.
2. **Publish crates to `crates.io` and rely on `docs.rs`**:
   - `docs.rs` automatically builds Rustdoc for every crate published to `crates.io` in an isolated offline Linux sandbox using a nightly toolchain ([docs.rs/about](https://docs.rs/about), [docs.rs/about/builds](https://docs.rs/about/builds)).
   - **Workspace caveat**: `docs.rs` unpacks each `.crate` archive independently without the root workspace `Cargo.toml`; any path dependency between workspace crates (`rst-core = { path = "../core" }`) requires the upstream crates to already be published to `crates.io` with version constraints ([docs.rs/about/builds](https://docs.rs/about/builds), [docs.rs/about/metadata](https://docs.rs/about/metadata)).
   - Because `rust-simulation-tools` does not yet publish its 9 Rust crates to `crates.io`, `docs.rs` is not available today without first establishing a multi-crate `crates.io` release pipeline.

---

## 3. Extracting Python API Reference from PyO3 Extension Modules

Because `rust_simulation_tools` is a compiled `cdylib` binary (`.so` / `.pyd`) with no pure-Python `.py` files, how each tool extracts signatures, types, and docstrings is the central technical decision.

### 3.1 How PyO3 Exposes Docstrings & Type Metadata

- **Docstrings (`///` → `__doc__`)**: PyO3 automatically compiles Rust triple-slash doc comments (`///`) on `#[pymodule]`, `#[pyclass]`, `#[pymethods]`, and `#[pyfunction]` items into Python runtime `__doc__` strings, inspectable via `obj.__doc__` and `help()` ([PyO3 Guide](https://pyo3.rs/), [PyO3/pyo3](https://github.com/PyO3/pyo3)).
- **Signatures (`#[pyo3(signature = (...))]`)**: PyO3 attaches runtime `__text_signature__` metadata from `#[pyo3(signature = ...)]`, which `crates/bindings/src/lib.rs` already uses across functions and methods ([PyO3 Guide](https://pyo3.rs/)). However, runtime `__text_signature__` does **not** carry rich Python type annotations (like `NDArray[np.float64]` or `Sequence[int]`), which static type checkers (`mypy`/`pyright`) and IDEs require.
- **Type Stub (`.pyi`) Generation Options**:
  1. **PyO3 built-in introspection (`experimental-inspect` + `pyo3-introspection` + `maturin --generate-stubs`)**: Enabling PyO3's `experimental-inspect` feature embeds JSON type metadata into the compiled binary; `pyo3_introspection` or `maturin build --generate-stubs` / `maturin develop --generate-stubs` extracts it into `.pyi` stubs ([PyO3 Guide](https://pyo3.rs/), [pyo3-introspection](https://docs.rs/pyo3-introspection/), [Maturin](https://www.maturin.rs/)). Note: still marked **experimental** in PyO3.
  2. **`Jij-Inc/pyo3-stub-gen`**: Semi-automatic, inventory-based stub generator for PyO3 that combines automatic Rust→Python type mapping with manual overrides ([Jij-Inc/pyo3-stub-gen](https://github.com/Jij-Inc/pyo3-stub-gen), [crates.io/crates/pyo3-stub-gen](https://crates.io/crates/pyo3-stub-gen)). Requires adding `"rlib"` alongside `"cdylib"` in `crates/bindings/Cargo.toml` and a small `stub_gen` binary target (`cargo run --bin stub_gen`), plus `#[gen_stub_pyfunction]` / `#[gen_stub_pyclass]` annotations.
  3. **Handwritten `.pyi` stubs (PEP 561)**: Maintain a `python/rust_simulation_tools/__init__.py` + `_rust_simulation_tools.pyi` (or top-level `rust_simulation_tools.pyi` + `py.typed`) manually in a mixed Rust/Python Maturin layout ([Maturin](https://www.maturin.rs/), [PEP 561](https://peps.python.org/pep-0561/)). Maturin automatically bundles `.pyi` and `py.typed` files into wheels ([Maturin](https://www.maturin.rs/)). Gives total control over NumPy array shapes/dtypes and docstrings, at the cost of manually keeping stubs in sync with `crates/bindings/src/` (can be CI-checked with a test comparing `__all__` / `dir(rust_simulation_tools)` against stub exports).

### 3.2 How `mkdocstrings-python` / Griffe Handles PyO3 Extensions

Griffe (the loader behind `mkdocstrings-python`) uses two distinct modes ([Griffe](https://mkdocstrings.github.io/griffe/), [mkdocstrings-python](https://mkdocstrings.github.io/python/)):

1. **Static AST visiting (default for `.py` and `.pyi`)**: Parses Python source or `.pyi` stub files without executing code. Cannot parse compiled `.so` binaries directly.
2. **Dynamic inspection (`allow_inspection: true`, default)**: When Griffe encounters a compiled extension module with no `.py` source, it falls back to importing the built module in Python and introspecting runtime objects (`__doc__`, `__text_signature__`, attributes) ([mkdocstrings-python](https://mkdocstrings.github.io/python/), [Griffe](https://mkdocstrings.github.io/griffe/)).
   - **Trade-off**: Dynamic inspection requires building and installing the Rust wheel (`maturin develop` / `maturin build`) in the docs CI job, and compiled modules often produce noisy low-level attributes or missing type annotations unless paired with `.pyi` stubs.
3. **Stub-first workflow (`find_stubs_package: true` and/or co-located `.pyi` + `allow_inspection: false`)**: Griffe natively reads `.pyi` stubs (and PEP 561 `-stubs` packages when `find_stubs_package: true`) to extract clean signatures, full Python type hints, and docstrings — **without even needing to compile Rust during the docs build** if docstrings live in (or are generated into) the `.pyi` file ([mkdocstrings-python](https://mkdocstrings.github.io/python/)).
4. **Docstring styles**: `docstring_style` supports `"google"` (default), `"numpy"`, `"sphinx"`, `"auto"`, or `null` (plain text) ([mkdocstrings-python](https://mkdocstrings.github.io/python/)). **Important for this repo**: Rustdoc-style `# Arguments` / `* \`arg\` - ...` in `crates/bindings/src/lib.rs` is *not* recognized as structured parameters by Google/NumPy/Sphinx parsers — binding docstrings will need to be standardized (e.g., Google or NumPy style) regardless of generator.

### 3.3 How Sphinx `autodoc` Handles PyO3 Extensions

- **Live import required**: `sphinx.ext.autodoc` imports the compiled `rust_simulation_tools` extension module at build time and reads runtime `__doc__` and attributes ([sphinx.ext.autodoc](https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html)). That means every Sphinx build (local, GitHub Actions, or Read the Docs) must have a built wheel installed in the Python environment.
- **C/Rust extension signatures**: When runtime introspection cannot determine full signatures, `autodoc` inspects the first line of `__doc__` for a signature pattern (`autodoc_docstring_signature = True`, enabled by default) and strips it from the body ([sphinx.ext.autodoc](https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html)). PyO3's `__text_signature__` works with `inspect.signature`, though type annotations are not present unless injected via `.pyi` stubs or documented in Napoleon `Args:`/`Parameters` sections.
- **Stub-only static parsing alternative**: `sphinx-autodoc2` parses Python/stub files statically without importing the compiled module, matching Griffe's static model ([sphinx-autodoc2](https://sphinx-autodoc2.readthedocs.io/en/latest/)).

---

## 4. Hosting, CI/CD, and Versioning

### 4.1 GitHub Pages (with GitHub Actions)

- **Official deployment pipeline**: GitHub's sanctioned Actions workflow uses `actions/configure-pages`, `actions/upload-pages-artifact`, and `actions/deploy-pages` (no `gh-pages` branch required for unversioned sites) ([GitHub Pages Docs](https://docs.github.com/en/pages), [actions/configure-pages](https://github.com/actions/configure-pages), [actions/upload-pages-artifact](https://github.com/actions/upload-pages-artifact), [actions/deploy-pages](https://github.com/actions/deploy-pages)).
- **Documented quotas & limits** ([About GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages), [actions/upload-pages-artifact](https://github.com/actions/upload-pages-artifact), [actions/deploy-pages](https://github.com/actions/deploy-pages)):
  - Published site size: **≤ 1 GB** (and recommended artifact tarball ≤ 1 GB).
  - Soft bandwidth limit: **100 GB/month**.
  - Build frequency: The 10 builds/hour soft limit does **not** apply to custom GitHub Actions workflows.
  - Deployment timeout: **10 minutes** (`600000` ms default in `actions/deploy-pages`).
- **Build advantage for `rust-simulation-tools`**: GitHub Actions already compiles `rust-simulation-tools` with `dtolnay/rust-toolchain@stable`, `actions/cache@v6`, and `maturin` in `.github/workflows/build.yml`. Docs builds can reuse the exact same Rust cache and even reuse the Linux wheel built in `build-wheels` on release tags.
- **Versioned docs on GitHub Pages**:
  - **MkDocs / Zensical + `mike`**: `jimporter/mike` (for MkDocs) or the official transitional fork `squidfunk/mike` (for Zensical) commits each version (`dev`, `0.3`, `latest`) into subdirectories on a `gh-pages` branch with a `versions.json` manifest ([jimporter/mike](https://github.com/jimporter/mike), [squidfunk/mike](https://github.com/squidfunk/mike), [Zensical Docs](https://zensical.org/docs/)). Note: `mike` pushes to the `gh-pages` branch (requiring `fetch-depth: 0` and `contents: write`), rather than `actions/deploy-pages` from a single artifact, unless you separately check out and re-upload the branch artifact.
  - **Sphinx multi-version on GitHub Pages**: Requires custom CI scripting (deploying each version to `/dev/`, `/0.3/`, etc. on `gh-pages`) paired with a theme switcher such as PyData Sphinx Theme's `switcher.json` ([PyData Sphinx Theme Version Switcher](https://pydata-sphinx-theme.readthedocs.io/en/stable/user_guide/version-dropdown.html)).
  - **PR previews**: Not built in; requires third-party preview actions or separate hosting.

### 4.2 Read the Docs (RTD)

- **Native Rust + `uv` + custom build support**: `.readthedocs.yaml` (v2) supports `build.os: ubuntu-24.04`, `build.tools.rust: "stable"` (or pinned versions like `"1.80"`), native `uv` dependency installation, and arbitrary `build.commands` outputting to `$READTHEDOCS_OUTPUT/html/` — meaning RTD can host **Sphinx, MkDocs, Zensical, and copied `target/doc` Rustdoc** alike ([RTD Config v2](https://docs.readthedocs.com/platform/stable/config-file/v2.html), [RTD Build Customization](https://docs.readthedocs.com/platform/stable/build-customization.html)).
- **Documented resource limits** ([RTD Builds](https://docs.readthedocs.com/platform/stable/builds.html)):
  - **Community tier**: **15 minutes** build time, **7 GB RAM**.
  - **Business tier**: **30 minutes** build time, **7 GB RAM** (both upgradable).
- **Rust/Maturin risk on RTD**: Compiling 10 Rust workspace crates + PyO3 + `numpy` from scratch without GitHub Actions' `target/` cache (and with `[profile.release]` having `lto = true` and `codegen-units = 1` in root `Cargo.toml`!) risks hitting the **7 GB RAM OOM killer** or **15-minute timeout** unless builds use debug/non-LTO profiles (`maturin develop` without `--release`), install prebuilt PyPI wheels for tagged releases, or parse static `.pyi` stubs without compiling Rust at all.
- **Built-in versioning & PR previews**: RTD natively manages multi-version builds (branches like `develop`/`main` and Git tags like `v0.3.0`) and **automatic Pull Request Previews** with GitHub status checks, PR comments, and visual diffs ([RTD Pull Requests](https://docs.readthedocs.com/platform/stable/pull-requests.html)).

### 4.3 Integration with `release-please` and `develop` → `main`

The repo's existing workflow (`.github/workflows/release-please.yml` + `build.yml`) maps cleanly onto either hosting model:

| Git event | Suggested docs target | GitHub Pages (`mike` / `gh-pages`) | Read the Docs |
| :--- | :--- | :--- | :--- |
| PR against `develop` or `main` | Build check (+ optional preview) | CI job builds docs (catches broken links/imports); no native live preview | Automatic live PR Preview + visual diff |
| Push to `develop` | `dev` version | `mike deploy --push dev` (or deploy `dev/` folder) | Activate `develop` branch version |
| `release-please` creates `vX.Y.Z` tag on `main` | `X.Y` + `latest` alias | Triggered via `release-please.yml` (`release_created == 'true'`) or `v*` tag → `mike deploy --push --update-aliases X.Y latest` | Automatic tag build (automation rules activate `v*` tags and update `stable`) |

---

## 5. Comparison Matrix Tailored to `rust-simulation-tools`

| Criterion | **Zensical + `mkdocstrings-python`** | **Material for MkDocs + `mkdocstrings-python`** | **Sphinx + MyST + PyData / Furo** |
| :--- | :--- | :--- | :--- |
| **Upstream health (2026)** | Active flagship successor (`squidfunk` + `mkdocstrings` team) | **Maintenance mode** (no new features; fixes through mid-2027) | Mature, actively maintained standard |
| **Reuse existing `.md` docs (`README`, `ADR`, `GLOSSARY`, `validation`)** | Seamless (pure Markdown) | Seamless (pure Markdown) | Good via MyST-Parser; API directives need `eval-rst` or `autodoc2` |
| **PyO3 API extraction** | Griffe dynamic inspection (compiled wheel) **or** static `.pyi` stubs (`allow_inspection: false`) | Same (Griffe) | `autodoc` live import (compiled wheel) + `napoleon`, or `sphinx-autodoc2` (static) |
| **Scientific features (LaTeX math, Intersphinx to NumPy)** | Math via MathJax/KaTeX; cross-refs via `mkdocstrings` inventories (`objects.inv` supported) | Same | Native Intersphinx + MathJax/KaTeX + deep scientific ecosystem |
| **Co-hosting `cargo doc` (`/rust/`)** | Copy `target/doc` into `site/rust/` in CI | Copy `target/doc` into `site/rust/` in CI | Copy `target/doc` into `_build/html/rust/` (or `html_extra_path`) |
| **GitHub Pages versioning** | `squidfunk/mike` transitional fork on `gh-pages` | `jimporter/mike` on `gh-pages` | Custom CI script + PyData `switcher.json` |
| **Read the Docs hosting** | Supported via `build.commands` (`$READTHEDOCS_OUTPUT/html/`) | Native `mkdocs:` key | Native `sphinx:` key |
| **Primary risk for this repo** | Early-stage `0.1.x` churn; transitional `mike` fork | Dead-end for new features; eventual migration needed | Heavier rST/Sphinx boilerplate; `conf.py` complexity |

---

## 6. Concrete Trade-offs & Open Design Decisions for `/grill-with-docs`

1. **Generator choice — Zensical vs. Sphinx (and ruling out Material for MkDocs for greenfield)**:
   - Starting fresh on Material for MkDocs means adopting a stack already in maintenance mode. The real choice is **Zensical + `mkdocstrings-python`** (Markdown-native, fast, modern UX, aligns with the repo's Markdown-heavy docs/ADRs/skills) vs. **Sphinx + MyST + PyData/Furo** (maximum stability, scientific-Python familiarity, native RTD integration).
2. **`.pyi` stubs vs. runtime-only introspection (and mixed-layout refactor)**:
   - Adding `.pyi` stubs solves **two problems at once**: IDE/type-checker support (`mypy`/`pyright`) for Python users *and* clean, fast, Rust-compile-free API doc extraction (via Griffe or `autodoc2`).
   - Decision needed: Should we keep the pure-`cdylib` layout and build the wheel in docs CI, or introduce `.pyi` stubs (handwritten vs. `pyo3-stub-gen` vs. experimental `maturin --generate-stubs`)?
3. **Docstring style standardization in `crates/bindings/src/`**:
   - Current `///` comments mix one-liners and Rustdoc-style `# Arguments` blocks, which neither `mkdocstrings` nor `napoleon` parses into structured parameter tables. We need to pick **NumPy style** (dominant in scientific Python/MD libraries) or **Google style** (default in `mkdocstrings-python`) and standardize all 24 classes and 31 functions.
4. **Hosting & versioning — GitHub Pages vs. Read the Docs**:
   - **GitHub Pages** keeps everything inside GitHub Actions (reusing the existing Rust/Cargo cache and release wheels, zero external accounts, no 7 GB RTD OOM risk from LTO/workspace builds), at the cost of managing `mike`/custom versioning and lacking built-in PR previews.
   - **Read the Docs** gives zero-maintenance multi-versioning (`stable`, `develop`, `v*`) and automatic PR previews, but requires care to stay under the **7 GB RAM / 15 min** Community build limits (e.g., debug/non-LTO `maturin develop`, or static `.pyi` stubs so RTD never compiles Rust).
5. **Rust API docs scope (`/rust/` subpath vs. defer until `crates.io`)**:
   - Co-hosting `cargo doc --no-deps --workspace --exclude rst-bindings` under `/rust/` is low-effort in GitHub Actions and immediately documents the 9 pure-Rust crates without requiring `crates.io` publication. Decide whether Rust crate docs are in v1 scope or deferred.
6. **Versioning policy (`develop` vs. `main` / `v*` tags)**:
   - Should the site publish a single `latest` version from `main`/tags at first (simplest: `actions/deploy-pages`, no `gh-pages` branch), or versioned `dev` (`develop`) + `X.Y` / `latest` (`v*` tags from `release-please`) from day one?
