#!/usr/bin/env python3
"""Bundle workspace Rustdoc output into site/rust/ with a landing index page."""

from __future__ import annotations

import argparse
import html
import os
import pathlib
import shutil
import subprocess
import sys

WORKSPACE_CRATES: list[tuple[str, str, str, str]] = [
    (
        "rst-core",
        "rst_core",
        "crates/core",
        "Unified Topology model, prmtop/inpcrd/DCD I/O, VMD selection parser, "
        "Kabsch alignment, PBC fragment unwrapping, and interaction fingerprints.",
    ),
    (
        "rst-mm",
        "rst_mm",
        "crates/mm",
        "Shared AMBER molecular-mechanics energy model: bonds, angles, dihedrals, "
        "1-4 SCEE/SCNB pairs, ff19SB CMAP bicubic splines, and LJ/Coulomb kernels.",
    ),
    (
        "rst-sasa",
        "rst_sasa",
        "crates/sasa",
        "Rayon-parallelized Shrake-Rupley solvent-accessible surface area (SASA) calculator.",
    ),
    (
        "rst-am1",
        "rst_am1",
        "crates/am1",
        "Semiempirical AM1 SCF electronic-structure solver and Mulliken population analysis.",
    ),
    (
        "rst-antechamber",
        "rst_antechamber",
        "crates/antechamber",
        "Small-molecule perception (rings, aromaticity), GAFF2 atom typing, "
        "AM1-BCC bond-charge corrections, and Gasteiger partial charges.",
    ),
    (
        "rst-tleap",
        "rst_tleap",
        "crates/tleap",
        "Force-field/frcmod/off library loaders, structure builders (PDB/mmCIF/mol2/SDF), "
        "OPC box solvation, counterion/salt placement, and prmtop writer.",
    ),
    (
        "rst-minimize",
        "rst_minimize",
        "crates/minimize",
        "Smooth PME reciprocal-space electrostatics, analytical forces (including CMAP "
        "and harmonic restraints), and steepest-descent/conjugate-gradient minimizer.",
    ),
    (
        "rst-mmpbsa",
        "rst_mmpbsa",
        "crates/mmpbsa",
        "OBC-I/OBC-II Generalized Born, multigrid Poisson-Boltzmann, nonpolar SA, "
        "solvent stripping, per-residue decomposition, and interaction/quasi-harmonic entropy.",
    ),
    (
        "rst-ipsae",
        "rst_ipsae",
        "crates/ipsae",
        "ipSAE, pDockQ, pDockQ2, LIS, and ipTM interface confidence scoring over PDB/mmCIF models.",
    ),
]


def render_landing_html() -> str:
    rows: list[str] = []
    for pkg_name, doc_dir, path_label, description in WORKSPACE_CRATES:
        rows.append(
            "        <tr>\n"
            f'          <td><a class="crate-link" href="{html.escape(doc_dir)}/index.html">'
            f"<code>{html.escape(pkg_name)}</code></a></td>\n"
            f"          <td><code>{html.escape(path_label)}</code></td>\n"
            f"          <td>{html.escape(description)}</td>\n"
            "        </tr>"
        )
    table_body = "\n".join(rows)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Rust API Documentation — rust-simulation-tools</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #ffffff;
      --surface: #f8f9fc;
      --text: #1c1f26;
      --muted: #525866;
      --border: #e2e6ef;
      --accent: #3f51b5;
      --accent-hover: #303f9f;
      --code-bg: #eef1f7;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #1e2129;
        --surface: #252934;
        --text: #e6e9f0;
        --muted: #a3abb9;
        --border: #353b4a;
        --accent: #7986cb;
        --accent-hover: #9fa8da;
        --code-bg: #2c313f;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }}
    header {{
      border-bottom: 1px solid var(--border);
      background: var(--surface);
    }}
    .container {{
      max-width: 960px;
      margin: 0 auto;
      padding: 1.25rem 1.5rem;
    }}
    nav {{
      display: flex;
      gap: 1.25rem;
      align-items: center;
      font-size: 0.95rem;
    }}
    nav a {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 500;
    }}
    nav a:hover {{
      color: var(--accent-hover);
      text-decoration: underline;
    }}
    main.container {{
      padding-top: 2rem;
      padding-bottom: 3rem;
    }}
    h1 {{
      margin: 0 0 0.5rem;
      font-size: 1.9rem;
      line-height: 1.25;
    }}
    p {{
      margin: 0.75rem 0;
    }}
    .lead {{
      color: var(--muted);
      font-size: 1.05rem;
    }}
    .note {{
      margin: 1.25rem 0 1.75rem;
      padding: 0.9rem 1.1rem;
      border-left: 4px solid var(--accent);
      background: var(--surface);
      border-radius: 0 6px 6px 0;
      font-size: 0.95rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 1.25rem;
      font-size: 0.95rem;
    }}
    th, td {{
      text-align: left;
      padding: 0.75rem 0.85rem;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{
      background: var(--surface);
      font-weight: 600;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.9em;
      background: var(--code-bg);
      padding: 0.12rem 0.35rem;
      border-radius: 4px;
    }}
    a.crate-link {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
      white-space: nowrap;
    }}
    a.crate-link:hover {{
      color: var(--accent-hover);
      text-decoration: underline;
    }}
    footer {{
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.88rem;
      margin-top: 2rem;
    }}
  </style>
</head>
<body>
  <header>
    <div class="container">
      <nav aria-label="Breadcrumb">
        <a href="../">&larr; Back to rust-simulation-tools docs</a>
        <a href="https://github.com/msinclair-py/rust-simulation-tools">GitHub Repository</a>
      </nav>
    </div>
  </header>

  <main class="container">
    <h1>Rust Workspace API Documentation</h1>
    <p class="lead">
      Unified <code>cargo doc</code> reference for the 9 pure-Rust domain crates in
      <code>rust-simulation-tools</code>.
    </p>

    <div class="note">
      <strong>Workspace layout &amp; conventions:</strong>
      All physics kernels, topology I/O, and analysis algorithms live in these 9 pure-Rust crates
      and use <strong>AMBER units</strong> end-to-end (&Aring;, &Aring;&sup2;, kcal/mol, <code>e</code>).
      The thin PyO3 translation crate (<code>rst-bindings</code>) is intentionally excluded so these
      docs build cleanly without linking <code>libpython</code>. Press <code>S</code> inside any crate
      page to search across all 9 crates at once.
    </div>

    <table>
      <thead>
        <tr>
          <th>Crate</th>
          <th>Workspace Path</th>
          <th>Responsibility</th>
        </tr>
      </thead>
      <tbody>
{table_body}
      </tbody>
    </table>
  </main>

  <footer>
    <div class="container">
      Built with <code>cargo doc --workspace --exclude rst-bindings --no-deps</code>.
    </div>
  </footer>
</body>
</html>
"""


def bundle_rustdoc(
    doc_dir: pathlib.Path,
    dest_dir: pathlib.Path,
) -> None:
    if not doc_dir.is_dir():
        raise FileNotFoundError(
            f"Rustdoc output directory does not exist: {doc_dir}. "
            "Run `cargo doc --workspace --exclude rst-bindings --no-deps` first."
        )

    if dest_dir.exists():
        shutil.rmtree(dest_dir)

    shutil.copytree(
        doc_dir,
        dest_dir,
        ignore=shutil.ignore_patterns(".lock", ".DS_Store"),
    )
    (dest_dir / "index.html").write_text(render_landing_html(), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--doc-dir",
        type=pathlib.Path,
        default=pathlib.Path("target/doc"),
        help="Path to generated cargo doc directory (default: target/doc)",
    )
    parser.add_argument(
        "--dest-dir",
        type=pathlib.Path,
        default=pathlib.Path("site/rust"),
        help="Destination directory inside built site (default: site/rust)",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Run `cargo doc --workspace --exclude rst-bindings --no-deps` before bundling",
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    doc_dir = args.doc_dir if args.doc_dir.is_absolute() else repo_root / args.doc_dir
    dest_dir = args.dest_dir if args.dest_dir.is_absolute() else repo_root / args.dest_dir

    if args.build:
        env = os.environ.copy()
        env.setdefault("RUSTDOCFLAGS", "-D warnings")
        result = subprocess.run(
            ["cargo", "doc", "--workspace", "--exclude", "rst-bindings", "--no-deps"],
            cwd=repo_root,
            env=env,
            check=False,
        )
        if result.returncode != 0:
            print(
                f"ERROR: cargo doc failed with exit code {result.returncode}",
                file=sys.stderr,
            )
            return result.returncode

    bundle_rustdoc(doc_dir, dest_dir)
    print(f"OK: Bundled {len(WORKSPACE_CRATES)} Rust crates and landing page into {dest_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
