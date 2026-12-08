# Zensical and GitHub Pages for documentation

We build the user-facing documentation site with Zensical and `mkdocstrings-python` (NumPy docstring style) and deploy it to GitHub Pages via GitHub Actions, co-hosting workspace `cargo doc` output under `/rust/`. Zensical is the official Markdown-native successor to Material for MkDocs and reuses our existing Markdown docs (`README.md`, `GLOSSARY.md`, `docs/validation/`) without a reStructuredText bridge, while GitHub Pages reuses our existing GitHub Actions Rust caches and avoids external hosting infrastructure.

## Considered Options

- Material for MkDocs: rejected because it entered maintenance mode in November 2025 with no new features planned, making it a dead end for a greenfield site.
- Sphinx with MyST-Parser and PyData/Furo: rejected because `conf.py` and the `eval-rst`/`autodoc` bridge add authoring and maintenance overhead compared to pure Markdown when `mkdocstrings-python` already covers NumPy docstrings and static `.pyi` parsing.
- Read the Docs: rejected because Community builds are capped at 15 minutes and 7 GB RAM (tight for a 10-crate Rust workspace with LTO), and GitHub Actions already owns our build and `release-please` pipelines.
- `docs.rs` for Rust crate docs: deferred because none of the 9 Rust domain crates are published to `crates.io`; co-hosting `cargo doc --no-deps --workspace --exclude rst-bindings` under `/rust/` documents them immediately.
