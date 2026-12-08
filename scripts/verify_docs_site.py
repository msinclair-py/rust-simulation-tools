#!/usr/bin/env python3
"""Verify the built Zensical documentation site meets publication contracts."""

from __future__ import annotations

import argparse
import html
import pathlib
import re
import subprocess
import sys

EXPECTED_SVGS = [
    "am1bcc_parity.svg",
    "mm_forces_parity.svg",
    "minimization_parity.svg",
    "mmpbsa_parity.svg",
    "md_stability.svg",
    "performance_comparison.svg",
]

EXPECTED_GLOSSARY_TERMS = [
    "Topology",
    "Prmtop",
    "Inpcrd",
    "Parameter set",
    "Frcmod",
    "CMAP",
    "tleap reference",
    "Fragment",
    "Subset selection",
]

EXCLUDED_TOP_LEVEL = [
    "adr",
    "agents",
    "research",
    "pb_optimization_plan",
    "pb_optimization_plan.html",
    "pb_optimization_plan.md",
]

PAGES_URL = "https://msinclair-py.github.io/rust-simulation-tools/"


def _visible_text(raw_html: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", raw_html))


def verify_site(repo_root: pathlib.Path, site_dir: pathlib.Path) -> list[str]:
    errors: list[str] = []

    if not site_dir.is_dir():
        return [f"Built site directory does not exist: {site_dir}"]

    # 1. Home / Getting Started page
    index_html = site_dir / "index.html"
    if not index_html.is_file():
        errors.append(f"Missing Home page: {index_html}")
    else:
        index_raw = index_html.read_text(encoding="utf-8")
        index_text = _visible_text(index_raw)
        for needle in ["pip install", "uv pip install", "kcal/mol", "Å", "Å²"]:
            if needle not in index_text:
                errors.append(f"Home page missing expected content: {needle!r}")
        if "arithmatex" not in index_raw:
            errors.append("Home page missing arithmatex math rendering markup")

    # 2. Validation & Benchmarks page + 6 SVGs
    validation_html = site_dir / "validation" / "index.html"
    if not validation_html.is_file():
        errors.append(f"Missing Validation page: {validation_html}")
    else:
        val_text = validation_html.read_text(encoding="utf-8")
        for svg in EXPECTED_SVGS:
            svg_path = site_dir / "validation" / svg
            if not svg_path.is_file():
                errors.append(f"Missing validation SVG in site output: {svg_path}")
            if svg not in val_text:
                errors.append(f"Validation HTML does not reference SVG: {svg}")

    # 3. Concepts / Glossary page
    glossary_html = site_dir / "glossary" / "index.html"
    if not glossary_html.is_file():
        errors.append(f"Missing Glossary page: {glossary_html}")
    else:
        glossary_raw = glossary_html.read_text(encoding="utf-8")
        if "--8<--" in glossary_raw:
            errors.append("Glossary page contains unexpanded pymdownx.snippets directive")
        glossary_text = _visible_text(glossary_raw)
        for term in EXPECTED_GLOSSARY_TERMS:
            if term not in glossary_text:
                errors.append(f"Glossary page missing canonical term: {term!r}")

    # 4. Excluded internal docs must be absent
    for rel in EXCLUDED_TOP_LEVEL:
        forbidden = site_dir / rel
        if forbidden.exists():
            errors.append(f"Excluded internal doc leaked into site output: {forbidden}")

    ds_stores = list(site_dir.rglob(".DS_Store"))
    if ds_stores:
        errors.append(f".DS_Store files leaked into site output: {ds_stores}")

    # 5. Repository README links to GitHub Pages URL
    readme = repo_root / "README.md"
    if not readme.is_file() or PAGES_URL not in readme.read_text(encoding="utf-8"):
        errors.append(f"README.md does not link to {PAGES_URL}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site-dir",
        type=pathlib.Path,
        default=pathlib.Path("site"),
        help="Path to the built Zensical site directory (default: site)",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Run `zensical build --clean --strict` before verifying",
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    site_dir = args.site_dir if args.site_dir.is_absolute() else repo_root / args.site_dir

    if args.build:
        result = subprocess.run(
            ["zensical", "build", "--clean", "--strict"],
            cwd=repo_root,
            check=False,
        )
        if result.returncode != 0:
            print(f"ERROR: zensical build failed with exit code {result.returncode}", file=sys.stderr)
            return result.returncode

    errors = verify_site(repo_root, site_dir)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print(
        f"OK: Verified Home, Validation ({len(EXPECTED_SVGS)} SVGs), "
        f"Glossary ({len(EXPECTED_GLOSSARY_TERMS)} terms), exclusions, and README link."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
