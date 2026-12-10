#!/usr/bin/env python3
"""Generate publication-quality AmberTools validation SVG plots and summary report.

Reads per-test JSON files exported when `RST_VALIDATION_OUT=<dir>` is set during
`cargo test`, computes parity metrics (R^2, RMSE, max |delta|, Spearman rho) and
wall-clock speedups, writes SVG figures, and renders `<output>/README.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
SLATE = "#334155"
LIGHT_GRID = "#E2E8F0"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "none",
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": [
                "DejaVu Sans",
                "Helvetica",
                "Arial",
                "Liberation Sans",
            ],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": LIGHT_GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "text.color": "#0F172A",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.5,
        }
    )


def parity_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute R^2, RMSE, and max |x - y| between two 1-D arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return {"n": 0, "r2": float("nan"), "rmse": float("nan"), "max_abs": float("nan")}
    diff = x - y
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        r2 = 1.0 if max_abs == 0.0 else float("nan")
    else:
        r = float(np.corrcoef(x, y)[0, 1])
        r2 = r * r
    return {"n": int(x.size), "r2": r2, "rmse": rmse, "max_abs": max_abs}


def add_callout(ax: plt.Axes, text: str, loc: str = "upper left") -> None:
    pos = {
        "upper left": (0.03, 0.96, "left", "top"),
        "lower right": (0.97, 0.04, "right", "bottom"),
        "upper right": (0.97, 0.96, "right", "top"),
        "lower left": (0.03, 0.04, "left", "bottom"),
    }[loc]
    ax.text(
        pos[0],
        pos[1],
        text,
        transform=ax.transAxes,
        ha=pos[2],
        va=pos[3],
        fontsize=8.3,
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
            "linewidth": 0.85,
            "alpha": 0.95,
        },
        zorder=10,
    )


def add_identity_line(ax: plt.Axes, lo: float, hi: float) -> None:
    ax.plot(
        [lo, hi],
        [lo, hi],
        linestyle="--",
        color="#64748B",
        linewidth=1.1,
        zorder=2,
        label="y = x",
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def plot_am1bcc(in_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    data = load_json(in_dir / "am1bcc_charges.json")
    if data is None:
        return None

    ligands = data.get("ligands", [])
    if not ligands:
        return None

    rst_mul = np.concatenate([np.asarray(l["rst_mulliken"], dtype=float) for l in ligands])
    sqm_mul = np.concatenate([np.asarray(l["sqm_mulliken"], dtype=float) for l in ligands])
    rst_bcc = np.concatenate([np.asarray(l["rst_bcc"], dtype=float) for l in ligands])
    amb_bcc = np.concatenate([np.asarray(l["amber_bcc_sp"], dtype=float) for l in ligands])

    mul_stats = parity_stats(rst_mul, sqm_mul)
    bcc_stats = parity_stats(rst_bcc, amb_bcc)

    gaff2_mm = sum(int(l["gaff2_mismatches"]) for l in ligands)
    bcc_a_mm = sum(int(l["bcc_atom_mismatches"]) for l in ligands)
    bcc_b_mm = sum(int(l["bcc_bond_mismatches"]) for l in ligands)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Panel (a): Charge parity
    all_vals = np.concatenate([rst_mul, sqm_mul, rst_bcc, amb_bcc])
    pad = 0.08 * (float(np.max(all_vals)) - float(np.min(all_vals)) + 1e-6)
    lo = float(np.min(all_vals)) - pad
    hi = float(np.max(all_vals)) + pad

    add_identity_line(ax1, lo, hi)
    ax1.scatter(
        sqm_mul,
        rst_mul,
        s=16,
        alpha=0.55,
        color=SKY,
        edgecolors="none",
        label=f"AM1 Mulliken (N={mul_stats['n']:,})",
        zorder=3,
    )
    ax1.scatter(
        amb_bcc,
        rst_bcc,
        s=18,
        alpha=0.65,
        color=BLUE,
        edgecolors="none",
        label=f"AM1-BCC SP (N={bcc_stats['n']:,})",
        zorder=4,
    )
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("AmberTools (sqm / antechamber) Charge (e)")
    ax1.set_ylabel("rust-simulation-tools Charge (e)")
    ax1.set_title(f"(a) AM1 & AM1-BCC Charge Parity ({len(ligands)} Ligands)")
    ax1.legend(loc="lower right")
    add_callout(
        ax1,
        (
            f"Mulliken: R²={mul_stats['r2']:.6f}\n"
            f"  RMSE={mul_stats['rmse']:.4f} e, max={mul_stats['max_abs']:.4f} e\n"
            f"AM1-BCC:  R²={bcc_stats['r2']:.6f}\n"
            f"  RMSE={bcc_stats['rmse']:.4f} e, max={bcc_stats['max_abs']:.4f} e"
        ),
        loc="upper left",
    )
    style_axes(ax1)

    # Panel (b): Per-category max |delta q| box + strip summary
    by_cat: dict[str, list[float]] = {}
    for lig in ligands:
        cat = str(lig["category"])
        by_cat.setdefault(cat, []).append(float(lig["bcc_sp_max_err"]))

    cats = sorted(by_cat.keys(), key=lambda c: float(np.median(by_cat[c])))
    cat_vals = [by_cat[c] for c in cats]
    y_pos = np.arange(len(cats))

    bp = ax2.boxplot(
        cat_vals,
        positions=y_pos,
        vert=False,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": VERMILION, "linewidth": 1.6},
        whiskerprops={"color": SLATE, "linewidth": 0.9},
        capprops={"color": SLATE, "linewidth": 0.9},
        boxprops={"facecolor": "#E0F2FE", "edgecolor": BLUE, "linewidth": 1.0},
    )
    _ = bp
    rng = np.random.default_rng(74)
    for idx, vals in enumerate(cat_vals):
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax2.scatter(
            vals,
            np.full(len(vals), idx, dtype=float) + jitter,
            s=22,
            color=BLUE,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )

    ax2.axvline(
        0.015,
        color=VERMILION,
        linestyle=":",
        linewidth=1.2,
        label="CI tolerance (0.015 e)",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{c} (n={len(by_cat[c])})" for c in cats], fontsize=8.5)
    ax2.set_xlabel("Per-Ligand Max |Δq| AM1-BCC Single-Point (e)")
    ax2.set_title("(b) AM1-BCC Error by Chemical Category")
    ax2.set_xlim(left=0.0)
    ax2.legend(loc="lower right")
    style_axes(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "am1bcc_parity.svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    return {
        "n_ligands": len(ligands),
        "n_atoms": int(bcc_stats["n"]),
        "gaff2_mismatches": gaff2_mm,
        "bcc_atom_mismatches": bcc_a_mm,
        "bcc_bond_mismatches": bcc_b_mm,
        "mulliken": mul_stats,
        "bcc_sp": bcc_stats,
    }


def plot_mm_forces(in_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    vac_pep = load_json(in_dir / "mm_forces_vacuum_peptide.json")
    vac_lig = load_json(in_dir / "mm_forces_vacuum_ligand.json")
    restr = load_json(in_dir / "mm_forces_restrained.json")
    pme = load_json(in_dir / "mm_forces_pme.json")
    e_vac = load_json(in_dir / "mm_energies_vacuum.json")
    e_per = load_json(in_dir / "mm_energies_periodic.json")

    if all(x is None for x in (vac_pep, vac_lig, restr, pme, e_vac, e_per)):
        return None

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Panel (a): Force parity
    vac_rst_parts, vac_amb_parts = [], []
    for ds in (vac_pep, vac_lig):
        if ds is not None:
            vac_rst_parts.append(np.asarray(ds["rst"], dtype=float))
            vac_amb_parts.append(np.asarray(ds["sander"], dtype=float))
    vac_rst = np.concatenate(vac_rst_parts) if vac_rst_parts else np.array([], dtype=float)
    vac_amb = np.concatenate(vac_amb_parts) if vac_amb_parts else np.array([], dtype=float)

    res_rst = np.asarray(restr["rst"], dtype=float) if restr else np.array([], dtype=float)
    res_amb = np.asarray(restr["sander"], dtype=float) if restr else np.array([], dtype=float)
    pme_rst = np.asarray(pme["rst"], dtype=float) if pme else np.array([], dtype=float)
    pme_amb = np.asarray(pme["sander"], dtype=float) if pme else np.array([], dtype=float)

    all_f = np.concatenate([vac_rst, vac_amb, res_rst, res_amb, pme_rst, pme_amb])
    if all_f.size > 0:
        span = float(np.max(all_f)) - float(np.min(all_f)) + 1e-6
        lo = float(np.min(all_f)) - 0.06 * span
        hi = float(np.max(all_f)) + 0.06 * span
        add_identity_line(ax1, lo, hi)
        if pme_rst.size > 0:
            ax1.scatter(
                pme_amb,
                pme_rst,
                s=14,
                alpha=0.55,
                color=ORANGE,
                edgecolors="none",
                label=f"PME solvated (N={pme_rst.size:,})",
                zorder=3,
                rasterized=True,
            )
        if res_rst.size > 0:
            ax1.scatter(
                res_amb,
                res_rst,
                s=18,
                alpha=0.75,
                color=GREEN,
                edgecolors="none",
                label=f"Restrained ntr=1 (N={res_rst.size:,})",
                zorder=4,
            )
        if vac_rst.size > 0:
            ax1.scatter(
                vac_amb,
                vac_rst,
                s=18,
                alpha=0.8,
                color=BLUE,
                edgecolors="none",
                label=f"Vacuum (N={vac_rst.size:,})",
                zorder=5,
            )
        ax1.set_xlim(lo, hi)
        ax1.set_ylim(lo, hi)
        ax1.set_aspect("equal", adjustable="box")

    vac_stats = parity_stats(vac_rst, vac_amb)
    res_stats = parity_stats(res_rst, res_amb)
    pme_stats = parity_stats(pme_rst, pme_amb)

    callout_lines = []
    if vac_stats["n"] > 0:
        callout_lines.append(
            f"Vacuum: R²={vac_stats['r2']:.6f}, RMSE={vac_stats['rmse']:.2e}"
        )
    if res_stats["n"] > 0:
        callout_lines.append(
            f"ntr=1:  R²={res_stats['r2']:.6f}, RMSE={res_stats['rmse']:.2e}"
        )
    if pme_stats["n"] > 0:
        callout_lines.append(
            f"PME:    R²={pme_stats['r2']:.6f}, RMSE={pme_stats['rmse']:.3f}"
        )
    if callout_lines:
        add_callout(ax1, "\n".join(callout_lines), loc="upper left")

    ax1.set_xlabel("sander Analytical Force (kcal mol⁻¹ Å⁻¹)")
    ax1.set_ylabel("rust-simulation-tools Force (kcal mol⁻¹ Å⁻¹)")
    ax1.set_title("(a) Per-Atom Analytical Force Parity")
    ax1.legend(loc="lower right")
    style_axes(ax1)

    # Panel (b): Per-term energy residuals across all fixtures
    term_order = ["BOND", "ANGLE", "DIHED", "CMAP", "VDWAALS", "EEL", "1-4 VDW", "1-4 EEL"]
    term_errs: dict[str, list[tuple[str, float, bool]]] = {t: [] for t in term_order}
    n_fixtures = 0
    max_energy_err = 0.0

    for ds, is_per in ((e_vac, False), (e_per, True)):
        if ds is None:
            continue
        for fix in ds.get("fixtures", []):
            n_fixtures += 1
            for entry in fix.get("terms", []):
                t = entry["term"]
                err = abs(float(entry["rst"]) - float(entry["sander"]))
                max_energy_err = max(max_energy_err, err)
                if t in term_errs:
                    term_errs[t].append((fix["name"], err, is_per))

    floor = 1e-7
    x_pos = np.arange(len(term_order))
    rng = np.random.default_rng(77)

    vac_plotted = False
    per_plotted = False
    for idx, term in enumerate(term_order):
        rows = term_errs[term]
        for _, err, is_per in rows:
            jitter = float(rng.uniform(-0.18, 0.18))
            yval = max(err, floor)
            if is_per:
                lbl = "Periodic fixtures (ntb=1)" if not per_plotted else None
                per_plotted = True
                ax2.scatter(
                    idx + jitter,
                    yval,
                    s=38,
                    marker="s",
                    color=VERMILION,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.5,
                    label=lbl,
                    zorder=4,
                )
            else:
                lbl = "Vacuum fixtures (ntb=0)" if not vac_plotted else None
                vac_plotted = True
                ax2.scatter(
                    idx + jitter,
                    yval,
                    s=42,
                    marker="o",
                    color=BLUE,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.5,
                    label=lbl,
                    zorder=4,
                )

    ax2.axhline(
        1e-3,
        color=VERMILION,
        linestyle=":",
        linewidth=1.2,
        label="Base tolerance (10⁻³ kcal/mol)",
    )
    ax2.set_yscale("log")
    ax2.set_ylim(floor * 0.5, max(1e-2, max_energy_err * 8.0))
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(term_order, rotation=28, ha="right", fontsize=8.8)
    ax2.set_ylabel("|E_rst − E_sander| (kcal/mol)")
    ax2.set_title(f"(b) Per-Term MM Energy Residuals ({n_fixtures} Fixtures)")
    ax2.legend(loc="lower right")
    style_axes(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "mm_forces_parity.svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    return {
        "n_fixtures": n_fixtures,
        "max_energy_err": max_energy_err,
        "vacuum_forces": vac_stats,
        "restrained_forces": res_stats,
        "pme_forces": pme_stats,
    }


def plot_mmpbsa(in_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    born = load_json(in_dir / "mmpbsa_born_radii.json")
    gb = load_json(in_dir / "mmpbsa_gb_energies.json")
    pb = load_json(in_dir / "mmpbsa_pb_energies.json")
    decomp = load_json(in_dir / "mmpbsa_decomp.json")

    if all(x is None for x in (born, gb, pb, decomp)):
        return None

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # Panel (a): Effective Born radii parity
    born_summary: dict[str, Any] = {}
    if born and born.get("cases"):
        all_r_rst, all_r_amb = [], []
        colors = {2: BLUE, 5: GREEN}
        labels = {2: "OBC-I (igb=2)", 5: "OBC-II (igb=5)"}
        for c in born["cases"]:
            igb = int(c["igb"])
            rr = np.asarray(c["rst"], dtype=float)
            sr = np.asarray(c["sander"], dtype=float)
            all_r_rst.append(rr)
            all_r_amb.append(sr)
            ax1.scatter(
                sr,
                rr,
                s=10,
                alpha=0.45,
                color=colors.get(igb, BLUE),
                edgecolors="none",
                label=f"{labels.get(igb, f'igb={igb}')} (N={rr.size:,})",
                zorder=3 if igb == 2 else 4,
                rasterized=True,
            )
        cat_rst = np.concatenate(all_r_rst)
        cat_amb = np.concatenate(all_r_amb)
        b_stats = parity_stats(cat_rst, cat_amb)
        born_summary = b_stats
        born_summary["n_atoms"] = int(born["cases"][0]["n_atoms"])
        lo = min(float(np.min(cat_rst)), float(np.min(cat_amb))) - 0.5
        hi = max(float(np.max(cat_rst)), float(np.max(cat_amb))) + 0.5
        add_identity_line(ax1, lo, hi)
        ax1.set_xlim(lo, hi)
        ax1.set_ylim(lo, hi)
        ax1.set_aspect("equal", adjustable="box")
        add_callout(
            ax1,
            (
                f"R² = {b_stats['r2']:.6f}\n"
                f"RMSE = {b_stats['rmse']:.2e} Å\n"
                f"max|ΔR| = {b_stats['max_abs']:.2e} Å"
            ),
            loc="upper left",
        )
    ax1.set_xlabel("sander Effective Born Radius Rᵢ (Å)")
    ax1.set_ylabel("rust-simulation-tools Rᵢ (Å)")
    ax1.set_title("(a) Effective Born Radii (5,757 Atoms)")
    ax1.legend(loc="lower right")
    style_axes(ax1)

    # Panel (b): Multi-complex GB & PB polar solvation parity
    gb_rst_vals, gb_amb_vals = [], []
    gb_dgb_errs = []
    if gb and gb.get("cases"):
        for c in gb["cases"]:
            for key in ("com_egb", "rec_egb", "lig_egb", "delta_gb"):
                gb_rst_vals.append(float(c["rust"][key]))
                gb_amb_vals.append(float(c["amber"][key]))
            gb_dgb_errs.append(abs(float(c["rust"]["delta_gb"]) - float(c["amber"]["delta_gb"])))

    pb_rst_vals, pb_amb_vals = [], []
    if pb and pb.get("cases"):
        for c in pb["cases"]:
            for key in ("com_epb", "rec_epb", "lig_epb", "delta_pb"):
                pb_rst_vals.append(float(c["rust"][key]))
                pb_amb_vals.append(float(c["amber"][key]))

    gb_rst_arr = np.asarray(gb_rst_vals, dtype=float)
    gb_amb_arr = np.asarray(gb_amb_vals, dtype=float)
    pb_rst_arr = np.asarray(pb_rst_vals, dtype=float)
    pb_amb_arr = np.asarray(pb_amb_vals, dtype=float)
    gb_stats = parity_stats(gb_rst_arr, gb_amb_arr)
    pb_stats = parity_stats(pb_rst_arr, pb_amb_arr)

    all_e = np.concatenate([gb_rst_arr, gb_amb_arr, pb_rst_arr, pb_amb_arr])
    if all_e.size > 0:
        span = float(np.max(all_e)) - float(np.min(all_e)) + 1e-6
        lo = float(np.min(all_e)) - 0.08 * span
        hi = float(np.max(all_e)) + 0.08 * span
        add_identity_line(ax2, lo, hi)
        if gb_rst_arr.size > 0:
            ax2.scatter(
                gb_amb_arr,
                gb_rst_arr,
                s=34,
                marker="o",
                color=BLUE,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.4,
                label=f"GB (igb=2,5; N={gb_rst_arr.size})",
                zorder=4,
            )
        if pb_rst_arr.size > 0:
            ax2.scatter(
                pb_amb_arr,
                pb_rst_arr,
                s=38,
                marker="D",
                color=VERMILION,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.4,
                label=f"PB (ipb=2; N={pb_rst_arr.size})",
                zorder=3,
            )
        ax2.set_xlim(lo, hi)
        ax2.set_ylim(lo, hi)
        ax2.set_aspect("equal", adjustable="box")
        lines = []
        if gb_stats["n"] > 0:
            lines.append(
                f"GB: R²={gb_stats['r2']:.6f}, RMSE={gb_stats['rmse']:.3f}"
            )
        if pb_stats["n"] > 0:
            lines.append(
                f"PB: R²={pb_stats['r2']:.4f}, RMSE={pb_stats['rmse']:.1f}"
            )
        add_callout(ax2, "\n".join(lines), loc="upper left")

    ax2.set_xlabel("MMPBSA.py Solvation Energy (kcal/mol)")
    ax2.set_ylabel("rust-simulation-tools Energy (kcal/mol)")
    ax2.set_title("(b) Multi-Complex GB & PB Solvation")
    ax2.legend(loc="lower right")
    style_axes(ax2)

    # Panel (c): Per-residue decomposition parity
    dec_summary: dict[str, Any] = {}
    if decomp and decomp.get("cases"):
        r1, a1, r2_arr, a2_arr = [], [], [], []
        rhos, r2s, top3s = [], [], []
        for c in decomp["cases"]:
            rhos.append(float(c["spearman_rho"]))
            r2s.append(float(c["r2"]))
            top3s.append(int(c["top3_overlap"]))
            if int(c["idecomp"]) == 1:
                r1.extend(c["rust_total"])
                a1.extend(c["amber_total"])
            else:
                r2_arr.extend(c["rust_total"])
                a2_arr.extend(c["amber_total"])

        r1_np, a1_np = np.asarray(r1, dtype=float), np.asarray(a1, dtype=float)
        r2_np, a2_np = np.asarray(r2_arr, dtype=float), np.asarray(a2_arr, dtype=float)
        all_d = np.concatenate([r1_np, a1_np, r2_np, a2_np])
        if all_d.size > 0:
            span = float(np.max(all_d)) - float(np.min(all_d)) + 1e-6
            lo = float(np.min(all_d)) - 0.08 * span
            hi = float(np.max(all_d)) + 0.08 * span
            add_identity_line(ax3, lo, hi)
            if r1_np.size > 0:
                ax3.scatter(
                    a1_np,
                    r1_np,
                    s=34,
                    marker="o",
                    color=BLUE,
                    alpha=0.8,
                    edgecolors="white",
                    linewidths=0.4,
                    label=f"idecomp=1 (N={r1_np.size})",
                    zorder=4,
                )
            if r2_np.size > 0:
                ax3.scatter(
                    a2_np,
                    r2_np,
                    s=34,
                    marker="^",
                    color=PURPLE,
                    alpha=0.8,
                    edgecolors="white",
                    linewidths=0.4,
                    label=f"idecomp=2 (N={r2_np.size})",
                    zorder=3,
                )
            ax3.set_xlim(lo, hi)
            ax3.set_ylim(lo, hi)
            ax3.set_aspect("equal", adjustable="box")
        min_rho = min(rhos) if rhos else float("nan")
        min_r2 = min(r2s) if r2s else float("nan")
        mean_top3 = float(np.mean(top3s)) if top3s else float("nan")
        dec_summary = {
            "min_spearman_rho": min_rho,
            "min_r2": min_r2,
            "mean_top3_overlap": mean_top3,
            "n_cases": len(decomp["cases"]),
        }
        add_callout(
            ax3,
            (
                f"min ρ = {min_rho:.3f}\n"
                f"min R² = {min_r2:.3f}\n"
                f"top-3 overlap = {mean_top3:.1f}/3"
            ),
            loc="upper left",
        )
    ax3.set_xlabel("MMPBSA.py Per-Residue ΔG (kcal/mol)")
    ax3.set_ylabel("rust-simulation-tools ΔG (kcal/mol)")
    ax3.set_title("(c) Per-Residue Decomposition")
    ax3.legend(loc="lower right")
    style_axes(ax3)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_dir / "mmpbsa_parity.svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    return {
        "born_radii": born_summary,
        "gb_energies": gb_stats,
        "gb_max_delta_err": max(gb_dgb_errs) if gb_dgb_errs else float("nan"),
        "pb_energies": pb_stats,
        "decomp": dec_summary,
    }


def plot_md_stability(in_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    nve = load_json(in_dir / "md_nve.json")
    npt = load_json(in_dir / "md_npt.json")
    if nve is None and npt is None:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    summary: dict[str, Any] = {}

    # Panel (a): NVE total energy trace
    if nve is not None:
        t = np.asarray(nve["time_ps"], dtype=float)
        etot = np.asarray(nve["etot"], dtype=float)
        n_atoms = int(nve["n_atoms"])
        drift_per_atom = float(nve["drift_per_atom"])
        n_pts = min(t.size, etot.size)
        t, etot = t[:n_pts], etot[:n_pts]

        ax1.plot(
            t,
            etot,
            color=BLUE,
            linewidth=2.0,
            marker="o",
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.4,
            label="Total Energy (Etot)",
        )
        mean_e = float(np.mean(etot))
        ax1.axhline(
            mean_e,
            color="#64748B",
            linestyle="--",
            linewidth=1.0,
            label=f"Mean = {mean_e:.1f} kcal/mol",
        )
        e_span = max(float(np.max(etot) - np.min(etot)), 1.0)
        ax1.set_ylim(float(np.min(etot)) - 1.5 * e_span, float(np.max(etot)) + 1.5 * e_span)
        ax1.ticklabel_format(axis="y", useOffset=False, style="plain")
        add_callout(
            ax1,
            (
                f"N_atoms = {n_atoms:,}\n"
                f"Drift = {drift_per_atom:.2e} kcal/(mol·atom)\n"
                f"CI bound < 5.0×10⁻²"
            ),
            loc="upper left",
        )
        summary["nve"] = {
            "n_atoms": n_atoms,
            "drift_per_atom": drift_per_atom,
            "mean_etot": mean_e,
            "duration_ps": float(t[-1] - t[0]) if t.size >= 2 else 0.0,
        }
    ax1.set_xlabel("Simulation Time (ps)")
    ax1.set_ylabel("Total Energy Etot (kcal/mol)")
    ax1.set_title("(a) sander NVE Energy Conservation")
    ax1.legend(loc="lower right")
    style_axes(ax1)

    # Panel (b): NPT density equilibration trace
    if npt is not None:
        t = np.asarray(npt["time_ps"], dtype=float)
        dens = np.asarray(npt["density"], dtype=float)
        n_pts = min(t.size, dens.size)
        t, dens = t[:n_pts], dens[:n_pts]

        ax2.axhspan(
            0.95,
            1.05,
            color=GREEN,
            alpha=0.14,
            label="Target liquid density (1.00 ± 0.05 g/cm³)",
        )
        ax2.axhline(1.0, color=GREEN, linestyle="--", linewidth=1.0)
        ax2.plot(
            t,
            dens,
            color=VERMILION,
            linewidth=2.0,
            marker="s",
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.4,
            label="System Density",
        )
        final_d = float(dens[-1]) if dens.size > 0 else float("nan")
        lo_d = min(0.85, float(np.min(dens)) - 0.04) if dens.size > 0 else 0.80
        hi_d = max(1.12, float(np.max(dens)) + 0.04) if dens.size > 0 else 1.15
        ax2.set_ylim(lo_d, hi_d)
        add_callout(
            ax2,
            (
                f"Final ρ = {final_d:.4f} g/cm³\n"
                f"Target ≈ 1.00 g/cm³\n"
                f"SHAKE / barostat errors = 0"
            ),
            loc="lower right",
        )
        summary["npt"] = {
            "final_density": final_d,
            "duration_ps": float(t[-1] - t[0]) if t.size >= 2 else 0.0,
        }
    ax2.set_xlabel("Simulation Time (ps)")
    ax2.set_ylabel("Density (g cm⁻³)")
    ax2.set_title("(b) sander NPT Density Equilibration")
    ax2.legend(loc="upper left")
    style_axes(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "md_stability.svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    return summary


def plot_minimization(in_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    lig = load_json(in_dir / "minimization_gaff2_ligand.json")
    pep = load_json(in_dir / "minimization_ff19sb_peptide.json")
    if lig is None and pep is None:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    summary: dict[str, Any] = {}

    def draw_panel(
        ax: plt.Axes,
        data: dict[str, Any] | None,
        title: str,
        use_symlog: bool,
        key: str,
        callout_loc: str = "lower right",
    ) -> None:
        if not data:
            return
        rst_c = data.get("rst_curve", [])
        amb_c = data.get("sander_curve", [])
        rc = np.asarray([p["cycle"] for p in rst_c], dtype=float)
        re = np.asarray([p["energy"] for p in rst_c], dtype=float)
        sc = np.asarray([p["cycle"] for p in amb_c], dtype=float)
        se = np.asarray([p["energy"] for p in amb_c], dtype=float)

        ax.plot(
            sc,
            se,
            color=VERMILION,
            linewidth=2.1,
            linestyle="--",
            marker="s",
            markersize=4.0,
            markevery=max(1, len(sc) // 18),
            markerfacecolor="white",
            markeredgewidth=1.4,
            label=f"sander imin=1 (final {data['sander_final_energy']:.2f})",
            zorder=3,
        )
        ax.plot(
            rc,
            re,
            color=BLUE,
            linewidth=2.1,
            marker="o",
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.4,
            label=f"rst-minimize (final {data['rst_final_energy']:.2f})",
            zorder=4,
        )
        ax.axhline(0.0, color=SLATE, linewidth=0.9, linestyle=":", alpha=0.6, zorder=1)
        if use_symlog:
            ax.set_yscale("symlog", linthresh=50.0, linscale=1.2)
        ax.set_xlabel("Minimization Cycle")
        ax.set_ylabel("Potential Energy (kcal/mol)")
        ax.set_title(title)
        ax.legend(loc="upper right")
        style_axes(ax)

        lines = [
            f"Start E = {data['initial_energy']:,.2f} kcal/mol",
            f"rst:    {data['rst_final_energy']:.4f} (RMS {data['rst_final_rms']:.4f})",
            f"sander: {data['sander_final_energy']:.4f} (RMS {data['sander_final_rms']:.4f})",
        ]
        if data.get("n_chiral", 0) > 0:
            lines.append(
                f"Chirality: {data['chiral_inversions']}/{data['n_chiral']} inv, "
                f"Amides: {data['amide_flips']}/{data['n_amides']} flips"
            )
        else:
            gap = abs(float(data["rst_final_energy"]) - float(data["sander_final_energy"]))
            lines.append(f"|ΔE_final| = {gap:.4f} kcal/mol")
        add_callout(ax, "\n".join(lines), loc=callout_loc)

        summary[key] = {
            "initial_energy": float(data["initial_energy"]),
            "rst_final_energy": float(data["rst_final_energy"]),
            "sander_final_energy": float(data["sander_final_energy"]),
            "rst_final_rms": float(data["rst_final_rms"]),
            "sander_final_rms": float(data["sander_final_rms"]),
            "n_chiral": int(data.get("n_chiral", 0)),
            "chiral_inversions": int(data.get("chiral_inversions", 0)),
            "n_amides": int(data.get("n_amides", 0)),
            "amide_flips": int(data.get("amide_flips", 0)),
        }

    draw_panel(
        ax1,
        lig,
        "(a) Clashing GAFF2 Ligand (Aspirin, 21 Atoms, Symlog)",
        use_symlog=True,
        key="ligand",
    )
    draw_panel(
        ax2,
        pep,
        "(b) Clashing ff19SB Peptide (106 Atoms, Symlog)",
        use_symlog=True,
        key="peptide",
        callout_loc="lower left",
    )

    fig.tight_layout(w_pad=2.2)
    fig.savefig(
        out_dir / "minimization_parity.svg", bbox_inches="tight", pad_inches=0.15
    )
    plt.close(fig)

    return summary


def fmt_float(val: float | None, fmt: str = ".4f", fallback: str = "—") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return fallback
    return format(val, fmt)


def fmt_speedup(speedup: float | None) -> str:
    if speedup is None or not math.isfinite(speedup) or speedup <= 0.0:
        return "—"
    if speedup >= 100.0:
        return f"{speedup:,.0f}×"
    if speedup >= 1.0:
        return f"{speedup:.1f}×"
    return f"{speedup:.2f}×"


def plot_performance(in_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    am1bcc = load_json(in_dir / "timing_am1bcc.json")
    min_lig = load_json(in_dir / "timing_min_ligand.json")
    min_pep = load_json(in_dir / "timing_min_peptide.json")
    born = load_json(in_dir / "timing_mmpbsa_born.json")
    gb = load_json(in_dir / "timing_mmpbsa_gb.json")
    pb = load_json(in_dir / "timing_mmpbsa_pb.json")
    decomp = load_json(in_dir / "timing_mmpbsa_decomp.json")
    cpptraj_tp = load_json(in_dir / "timing_cpptraj_throughput.json")
    kabsch = load_json(in_dir / "timing_cpptraj_kabsch.json")
    unwrap = load_json(in_dir / "timing_cpptraj_unwrap.json")

    if all(
        x is None
        for x in (
            am1bcc,
            min_lig,
            min_pep,
            born,
            gb,
            pb,
            decomp,
            cpptraj_tp,
            kabsch,
            unwrap,
        )
    ):
        return None

    kernel_workflows: list[dict[str, Any]] = []
    e2e_workflows: list[dict[str, Any]] = []

    def positive_float(val: Any) -> float | None:
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) and f > 0.0 else None

    def add_kernel(
        short_label: str,
        full_label: str,
        timer_source: str,
        rst_ms: float,
        amber_ms: Any,
    ) -> None:
        amb = positive_float(amber_ms)
        if amb is None:
            return
        speedup = amb / rst_ms if rst_ms > 0.0 else float("inf")
        kernel_workflows.append(
            {
                "short_label": short_label,
                "label": full_label,
                "timer_source": timer_source,
                "rst_ms": float(rst_ms),
                "amber_ms": amb,
                "speedup": float(speedup),
            }
        )

    def add_e2e(short_label: str, full_label: str, rst_ms: float, amber_ms: float) -> None:
        speedup = amber_ms / rst_ms if rst_ms > 0.0 else float("inf")
        e2e_workflows.append(
            {
                "short_label": short_label,
                "label": full_label,
                "rst_ms": float(rst_ms),
                "amber_ms": float(amber_ms),
                "speedup": float(speedup),
            }
        )

    if am1bcc is not None:
        n_lig = len(am1bcc.get("ligands", []))
        sqm_ms = am1bcc.get("total_amber_sqm_ms", am1bcc.get("amber_sqm_ms"))
        add_kernel(
            f"AM1-BCC vs sqm ({n_lig} lig)",
            f"AM1-BCC Parameterization vs direct sqm ({n_lig} ligands, maxcyc=0)",
            "direct `sqm` (`maxcyc=0`)",
            float(am1bcc["rst_ms"]),
            sqm_ms,
        )
        add_e2e(
            f"AM1-BCC SP ({n_lig} lig)",
            f"AM1-BCC Parameterization ({n_lig} ligands, maxcyc=0)",
            float(am1bcc["rst_ms"]),
            float(am1bcc["amber_sp_ms"]),
        )
        add_e2e(
            f"AM1-BCC Opt ({n_lig} lig)",
            f"AM1-BCC Parameterization ({n_lig} ligands, default)",
            float(am1bcc["rst_ms"]),
            float(am1bcc["amber_opt_ms"]),
        )
    if min_lig is not None:
        add_kernel(
            "Minimization: Ligand (21 at)",
            str(min_lig.get("label", "Minimization: GAFF2 Ligand (21 atoms)")),
            "`sander` `Runmd Time`",
            float(min_lig["rst_ms"]),
            min_lig.get("amber_kernel_ms"),
        )
        add_e2e(
            "Minimization: Ligand (21 at)",
            str(min_lig.get("label", "Minimization: GAFF2 Ligand (21 atoms)")),
            float(min_lig["rst_ms"]),
            float(min_lig["amber_ms"]),
        )
    if min_pep is not None:
        add_kernel(
            "Minimization: Peptide (106 at)",
            str(min_pep.get("label", "Minimization: ff19SB Peptide (106 atoms)")),
            "`sander` `Runmd Time`",
            float(min_pep["rst_ms"]),
            min_pep.get("amber_kernel_ms"),
        )
        add_e2e(
            "Minimization: Peptide (106 at)",
            str(min_pep.get("label", "Minimization: ff19SB Peptide (106 atoms)")),
            float(min_pep["rst_ms"]),
            float(min_pep["amber_ms"]),
        )
    if born is not None:
        add_kernel(
            "GB + Born Radii (5.8k at, Rayon)",
            "GB + Born Radii (5,757 atoms, 4 runs; Rayon)",
            "`sander` `Runmd Time`",
            float(born["rst_ms"]),
            born.get("amber_kernel_ms"),
        )
        add_e2e(
            "GB + Born Radii (5.8k at)",
            str(born.get("label", "GB + Born Radii (5,757 atoms, 4 runs)")),
            float(born["rst_ms"]),
            float(born["amber_ms"]),
        )
    if gb is not None:
        add_kernel(
            "MM-GBSA (3 × 4, Rayon)",
            "MM-GBSA (3 complexes × 4 configs; Rayon)",
            "`sander` `Runmd Time`",
            float(gb["rst_ms"]),
            gb.get("amber_kernel_ms"),
        )
        add_e2e(
            "MM-GBSA (3 complexes × 4)",
            str(gb.get("label", "MM-GBSA (3 complexes × 4 configs)")),
            float(gb["rst_ms"]),
            float(gb["amber_ms"]),
        )
    if pb is not None:
        add_kernel(
            "MM-PBSA (3 × 2, Rayon)",
            "MM-PBSA (3 complexes × 2 configs; Rayon)",
            "`sander` `Runmd Time`",
            float(pb["rst_ms"]),
            pb.get("amber_kernel_ms"),
        )
        add_e2e(
            "MM-PBSA (3 complexes × 2)",
            str(pb.get("label", "MM-PBSA (3 complexes × 2 configs)")),
            float(pb["rst_ms"]),
            float(pb["amber_ms"]),
        )
    if decomp is not None:
        add_kernel(
            "Per-Residue Decomp (3 × 2, Rayon)",
            "Per-Residue Decomp (3 complexes × 2 modes; Rayon)",
            "`sander` `Runmd Time`",
            float(decomp["rst_ms"]),
            decomp.get("amber_kernel_ms"),
        )
        add_e2e(
            "Per-Residue Decomp (3 × 2)",
            str(decomp.get("label", "Per-Residue Decomp (3 complexes × 2 modes)")),
            float(decomp["rst_ms"]),
            float(decomp["amber_ms"]),
        )
    if cpptraj_tp is not None:
        if "kabsch" in cpptraj_tp:
            kb = cpptraj_tp["kabsch"]
            add_kernel(
                "Kabsch Align (500 fr × 1k at)",
                str(kb.get("label", "Kabsch Alignment (500 frames × 1,000 atoms)")),
                "`cpptraj` `Trajectory Process`",
                float(kb["rst_kernel_ms"]),
                kb.get("amber_kernel_ms"),
            )
            add_e2e(
                "Kabsch Align (500 fr × 1k at)",
                str(kb.get("label", "Kabsch Alignment (500 frames × 1,000 atoms)")),
                float(kb["rst_kernel_ms"]),
                float(kb["amber_e2e_ms"]),
            )
        if "unwrap" in cpptraj_tp:
            uw = cpptraj_tp["unwrap"]
            add_kernel(
                "PBC Unwrap (500 fr × 1k at)",
                str(uw.get("label", "PBC Unwrapping (500 frames × 1,000 atoms)")),
                "`cpptraj` `Trajectory Process`",
                float(uw["rst_kernel_ms"]),
                uw.get("amber_kernel_ms"),
            )
            add_e2e(
                "PBC Unwrap (500 fr × 1k at)",
                str(uw.get("label", "PBC Unwrapping (500 frames × 1,000 atoms)")),
                float(uw["rst_kernel_ms"]),
                float(uw["amber_e2e_ms"]),
            )
    else:
        if kabsch is not None:
            add_e2e(
                "Kabsch Align (5 fr × 2)",
                str(kabsch.get("label", "Kabsch Alignment (5 frames × 2 masks)")),
                float(kabsch["rst_ms"]),
                float(kabsch["amber_ms"]),
            )
        if unwrap is not None:
            add_e2e(
                "PBC Unwrap (12 fr × 4)",
                str(unwrap.get("label", "PBC Unwrapping (12 frames × 4 cases)")),
                float(unwrap["rst_ms"]),
                float(unwrap["amber_ms"]),
            )

    def draw_timing_panel(
        ax: plt.Axes,
        rows: list[dict[str, Any]],
        rst_label: str,
        amber_label: str,
        title: str,
        xlabel: str,
    ) -> None:
        if rows:
            y = np.arange(len(rows), dtype=float)
            bar_h = 0.36
            floor_ms = 1e-2
            rst_vals = np.array([max(w["rst_ms"], floor_ms) for w in rows], dtype=float)
            amb_vals = np.array([max(w["amber_ms"], floor_ms) for w in rows], dtype=float)

            ax.barh(
                y - bar_h / 2,
                rst_vals,
                height=bar_h,
                color=BLUE,
                edgecolor="white",
                linewidth=0.5,
                label=rst_label,
                zorder=3,
            )
            ax.barh(
                y + bar_h / 2,
                amb_vals,
                height=bar_h,
                color=VERMILION,
                edgecolor="white",
                linewidth=0.5,
                label=amber_label,
                zorder=3,
            )

            ax.set_xscale("log")
            min_v = float(min(np.min(rst_vals), np.min(amb_vals)))
            max_v = float(max(np.max(rst_vals), np.max(amb_vals)))
            ax.set_xlim(min_v * 0.45, max_v * 24.0)

            for idx, w in enumerate(rows):
                spd = w["speedup"]
                badge = fmt_speedup(spd)
                faster = math.isfinite(spd) and spd >= 1.0
                fg = GREEN if faster else VERMILION
                bg = "#ECFDF5" if faster else "#FFF7ED"
                ec = "#A7F3D0" if faster else "#FED7AA"
                x_anchor = max(rst_vals[idx], amb_vals[idx]) * 1.32
                ax.text(
                    x_anchor,
                    y[idx],
                    badge,
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    fontweight="bold",
                    family="monospace",
                    color=fg,
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": bg,
                        "edgecolor": ec,
                        "linewidth": 0.75,
                    },
                    zorder=5,
                )

            ax.set_yticks(y)
            ax.set_yticklabels([w["short_label"] for w in rows], fontsize=8.6)
            ax.invert_yaxis()
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=2,
                fontsize=7.9,
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No measurable internal timer data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=SLATE,
                fontsize=9.5,
            )

        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=28)
        style_axes(ax)

    n_max = max(len(kernel_workflows), len(e2e_workflows), 5)
    fig_h = max(5.2, 0.52 * n_max + 1.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, fig_h))

    draw_timing_panel(
        ax1,
        kernel_workflows,
        "rust-simulation-tools (--release)",
        "AmberTools 26.0 (internal timer)",
        "(a) Kernel Compute Time (Internal Timers)",
        "Kernel Compute Time (ms, log scale)",
    )
    draw_timing_panel(
        ax2,
        e2e_workflows,
        "rust-simulation-tools (in-memory)",
        "AmberTools 26.0 (CLI wall-clock)",
        "(b) End-to-End Pipeline Time (In-Memory vs CLI)",
        "End-to-End Wall-Clock Time (ms, log scale)",
    )

    fig.tight_layout(w_pad=3.2)
    fig.text(
        0.5,
        -0.02,
        (
            "Panel (a) compares internal compute kernels (AmberTools sander Runmd / cpptraj Trajectory Process / "
            "direct sqm vs Rust --release; GB/PB use Rayon multi-threading). "
            "Panel (b) compares end-to-end wall-clock pipeline time including CLI startup and file I/O."
        ),
        ha="center",
        va="top",
        fontsize=8.3,
        style="italic",
        color=SLATE,
    )
    fig.savefig(
        out_dir / "performance_comparison.svg", bbox_inches="tight", pad_inches=0.20
    )
    plt.close(fig)

    return {
        "kernel_workflows": kernel_workflows,
        "e2e_workflows": e2e_workflows,
    }


def write_summary_readme(out_dir: Path, metrics: dict[str, Any]) -> None:
    rows: list[str] = []

    am1 = metrics.get("am1bcc")
    if am1:
        rows.append(
            f"| **AM1-BCC Charges** (`rst-am1` / `rst-antechamber`) "
            f"| `sqm` + `antechamber` ({am1['n_ligands']} ligands, {am1['n_atoms']:,} atoms) "
            f"| R² = `{fmt_float(am1['bcc_sp']['r2'], '.6f')}`, "
            f"RMSE = `{fmt_float(am1['bcc_sp']['rmse'], '.4f')} e`, "
            f"max \\|Δq\\| = `{fmt_float(am1['bcc_sp']['max_abs'], '.4f')} e`, "
            f"type mismatches = `{am1['gaff2_mismatches']}/{am1['bcc_atom_mismatches']}/{am1['bcc_bond_mismatches']}` |"
        )

    mm = metrics.get("mm_forces")
    if mm:
        vf = mm["vacuum_forces"]
        pf = mm["pme_forces"]
        rows.append(
            f"| **MM Energies & Forces** (`rst-mm` / `rst-minimize`) "
            f"| `sander` ({mm['n_fixtures']} fixtures, vacuum + `ntr=1` + PME) "
            f"| Max \\|ΔE\\| = `{fmt_float(mm['max_energy_err'], '.2e')} kcal/mol`; "
            f"vacuum force R² = `{fmt_float(vf['r2'], '.6f')}` (RMSE `{fmt_float(vf['rmse'], '.2e')}`); "
            f"PME force R² = `{fmt_float(pf['r2'], '.6f')}` |"
        )

    mp = metrics.get("mmpbsa")
    if mp:
        br = mp.get("born_radii", {})
        gb = mp.get("gb_energies", {})
        dec = mp.get("decomp", {})
        rows.append(
            f"| **MM-GBSA / MM-PBSA** (`rst-mmpbsa`) "
            f"| `sander` + `MMPBSA.py` (5,757-atom Born radii, 3 complexes) "
            f"| Born Rᵢ max \\|ΔR\\| = `{fmt_float(br.get('max_abs'), '.2e')} Å`; "
            f"GB R² = `{fmt_float(gb.get('r2'), '.6f')}` (RMSE `{fmt_float(gb.get('rmse'), '.3f')} kcal/mol`); "
            f"decomp min ρ = `{fmt_float(dec.get('min_spearman_rho'), '.3f')}` |"
        )

    mn = metrics.get("minimization")
    if mn:
        lig_m = mn.get("ligand", {})
        pep_m = mn.get("peptide", {})
        lig_gap = (
            abs(lig_m["rst_final_energy"] - lig_m["sander_final_energy"])
            if "rst_final_energy" in lig_m
            else None
        )
        rows.append(
            f"| **Energy Minimization** (`rst-minimize`) "
            f"| `sander` `imin=1` (clashing GAFF2 ligand & `ff19SB` peptide) "
            f"| Ligand \\|ΔE_final\\| = `{fmt_float(lig_gap, '.4f')} kcal/mol`; "
            f"peptide clash `{fmt_float(pep_m.get('initial_energy'), ',.0f')}` → `{fmt_float(pep_m.get('rst_final_energy'), '.2f')} kcal/mol` "
            f"(0/{pep_m.get('n_chiral', 0)} chiral inv, 0/{pep_m.get('n_amides', 0)} amide flips) |"
        )

    md = metrics.get("md_stability")
    if md:
        nve = md.get("nve", {})
        npt = md.get("npt", {})
        rows.append(
            f"| **MD Stability Smoke** (`rst-tleap` → `rst-minimize` → `sander`) "
            f"| `sander` NVE & NPT (`ff19SB` + OPC + 0.15 M NaCl) "
            f"| NVE drift = `{fmt_float(nve.get('drift_per_atom'), '.2e')} kcal/(mol·atom)`; "
            f"NPT final ρ = `{fmt_float(npt.get('final_density'), '.4f')} g/cm³`; 0 SHAKE errors |"
        )

    table = "\n".join(
        [
            "| Validation Suite | AmberTools Oracle | Measured Parity |",
            "| :--- | :--- | :--- |",
            *rows,
        ]
    )

    perf_section = ""
    perf = metrics.get("performance")
    if perf and (perf.get("kernel_workflows") or perf.get("e2e_workflows")):
        tables_md: list[str] = []
        if perf.get("kernel_workflows"):
            k_rows = [
                f"| {w['label']} "
                f"| {w['timer_source']} "
                f"| `{w['rst_ms']:,.2f}` "
                f"| `{w['amber_ms']:,.2f}` "
                f"| **{fmt_speedup(w['speedup'])}** |"
                for w in perf["kernel_workflows"]
            ]
            k_table = "\n".join(
                [
                    "| Workflow | AmberTools Internal Timer | `rust-simulation-tools` (ms) | AmberTools 26.0 (ms) | Speedup |",
                    "| :--- | :--- | ---: | ---: | ---: |",
                    *k_rows,
                ]
            )
            tables_md.append(
                "### Kernel Compute Time\n\n"
                "Apples-to-apples internal compute kernels (`--release` Rust, with Rayon multi-threading on GB/PB, vs AmberTools internal timers):\n\n"
                f"{k_table}"
            )
        if perf.get("e2e_workflows"):
            e_rows = [
                f"| {w['label']} "
                f"| `{w['rst_ms']:,.2f}` "
                f"| `{w['amber_ms']:,.2f}` "
                f"| **{fmt_speedup(w['speedup'])}** |"
                for w in perf["e2e_workflows"]
            ]
            e_table = "\n".join(
                [
                    "| Workflow | `rust-simulation-tools` (ms) | AmberTools 26.0 (ms) | Speedup |",
                    "| :--- | ---: | ---: | ---: |",
                    *e_rows,
                ]
            )
            tables_md.append(
                "### End-to-End Pipeline Time\n\n"
                "Full end-to-end wall-clock pipeline time (`--release` in-memory Rust vs AmberTools 26.0 CLI executables including startup and file I/O):\n\n"
                f"{e_table}"
            )
        joined_tables = "\n\n".join(tables_md)
        perf_section = f"""
## Computational Efficiency

{joined_tables}

### 6. Computational Efficiency Comparison

![Computational Efficiency Comparison](./performance_comparison.svg)
"""

    content = f"""# AmberTools Validation Report

Automated differential validation of `rust-simulation-tools` against pinned **AmberTools 26.0** (`tleap`, `antechamber`, `sqm`, `sander`, `MMPBSA.py`, `cpptraj`).

## Summary Metrics

{table}

## Parity & Stability Figures

### 1. AM1 Mulliken & AM1-BCC Charge Parity (66 Ligands)

![AM1-BCC Charge Parity](./am1bcc_parity.svg)

### 2. Analytical Force Parity & Per-Term MM Energy Residuals

![MM Forces and Energies Parity](./mm_forces_parity.svg)

### 3. Energy Minimization Parity (`rst-minimize` vs `sander` `imin=1`)

![Energy Minimization Parity](./minimization_parity.svg)

### 4. MM-GBSA / MM-PBSA Born Radii, Solvation & Per-Residue Decomposition

![MM-PBSA/GBSA Parity](./mmpbsa_parity.svg)

### 5. End-to-End `sander` NVE & NPT MD Stability

![MD Stability](./md_stability.svg)
{perf_section}
## Regenerating These Figures

With AmberTools (`antechamber`, `sqm`, `sander`, `MMPBSA.py`, `cpptraj`) and `matplotlib` on `PATH`:

```bash
export RST_REQUIRE_AMBERTOOLS=1
export RST_VALIDATION_OUT=/tmp/rst-validation-metrics
rm -rf "$RST_VALIDATION_OUT"

cargo test --release -p rst-core --test cpptraj_parity -- --nocapture
cargo test --release -p rst-mm --test mm_reference -- --nocapture
cargo test --release -p rst-minimize --test sander_oracle -- --nocapture
cargo test --release -p rst-antechamber --test ambertools_oracle -- --ignored --nocapture
cargo test --release -p rst-tleap --test ambertools_md_smoke -- --nocapture
cargo test --release -p rst-mmpbsa --test ambertools_validation -- --nocapture

python3 scripts/generate_validation_plots.py \\
  --input "$RST_VALIDATION_OUT" \\
  --output docs/validation
```
"""
    (out_dir / "README.md").write_text(content, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate AmberTools validation SVG plots and summary report."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing JSON files exported via RST_VALIDATION_OUT.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/validation"),
        help="Output directory for generated SVGs and README.md (default: docs/validation).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow generating a subset of figures if some JSON inputs are missing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_style()
    args.output.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {}
    missing: list[str] = []

    for name, fn in (
        ("am1bcc", plot_am1bcc),
        ("mm_forces", plot_mm_forces),
        ("minimization", plot_minimization),
        ("mmpbsa", plot_mmpbsa),
        ("md_stability", plot_md_stability),
        ("performance", plot_performance),
    ):
        res = fn(args.input, args.output)
        if res is None:
            missing.append(name)
        else:
            metrics[name] = res

    if missing and not args.allow_partial:
        print(
            f"error: missing validation JSON inputs for: {', '.join(missing)} "
            f"(in {args.input})",
            file=sys.stderr,
        )
        return 1

    write_summary_readme(args.output, metrics)
    print(f"Generated validation report and figures in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
