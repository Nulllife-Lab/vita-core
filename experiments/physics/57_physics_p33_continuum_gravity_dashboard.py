"""
VITA Level 3 Physics (P3.3): Asymptotic Continuum-Limit & Discrete Ollivier-Ricci Gravity Dashboard
===================================================================================================
Reads outputs/physics/57_physics_p33_continuum_gravity_summary.json produced by
src/physics/rust_ruliology/src/bin/vita_continuum_gravity.rs (50x scale-up from
N=320 to N=16,000 + exact W_1 Ollivier-Ricci curvature + geodesic focusing ratio)
and generates a 6-panel dark-theme scientific dashboard:
  - outputs/physics/57_physics_p33_continuum_gravity.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    summary_path = out_dir / "57_physics_p33_continuum_gravity_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing P3.3 summary JSON: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    reports = data["reports"]
    cands = [r for r in reports if not r["is_control"]]
    ctrls = [r for r in reports if r["is_control"]]
    vc = data["verdict_counts"]

    survivors = [r for r in cands if r["asymptotic_verdict"] == "ASYMPTOTIC 3D SURVIVOR"]
    survivors.sort(key=lambda r: abs(r["d_at_max_scale"] - 3.0))

    print(f"Loaded P3.3 Continuum & Ollivier-Ricci Gravity ({data['elapsed_s']:.2f} s)")
    print(f"  Verdicts across {len(cands)} P3.2 candidates: {vc}")
    print(f"  Asymptotic 3D Survivors at N=16,000: {len(survivors)} / {len(cands)}")

    # -----------------------------------------------------------------------
    # 6-Panel Dark-Theme Scientific Dashboard
    # -----------------------------------------------------------------------
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    v_cols = {
        "ASYMPTOTIC 3D SURVIVOR": "#3fb950",
        "RG FLOW -> 2D MANIFOLD": "#58a6ff",
        "RG FLOW -> 1D FILAMENT": "#8b949e",
        "ASYMPTOTIC HUB / BLOWUP": "#f85149",
        "FINITE-SIZE STALL": "#f0883e",
        "CONTROL: 2D MANIFOLD": "#a371f7",
        "CONTROL: 1D LINE": "#d2a8ff",
    }

    fig = plt.figure(figsize=(18.8, 11.6), facecolor=bg_c)
    fig.suptitle(
        f"VITA Level 3 Physics (P3.3): 50× Asymptotic Continuum-Limit (N = 320 → 16,000) & Exact Ollivier-Ricci Discrete Gravity\n"
        f"{len(cands)} P3.2 3D Candidates + {len(ctrls)} Controls Audited in {data['elapsed_s']:.2f} s • "
        f"{len(survivors)}/{len(cands)} Survived 50× Scale-Up as Bounded Asymptotic 3D Manifolds",
        color=txt_c,
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.975, top=0.88, bottom=0.07, wspace=0.27, hspace=0.33)

    # --- Panel 1 (Top-Left): 50x Scale-Up RG Dimension Flow d_eff(N) from N=320 -> 16,000 ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    ax1.axhspan(2.45, 3.65, color="#3fb950", alpha=0.09, label="Asymptotic 3D Band")
    ax1.axhline(3.0, color="#ffd700", ls="--", lw=1.1)
    ax1.axhline(2.0, color="#58a6ff", ls=":", lw=1.0, alpha=0.7)
    ax1.axhline(1.0, color="#8b949e", ls=":", lw=1.0, alpha=0.7)
    seen_lbl = set()
    for r in cands + ctrls:
        ns = [pt["actual_n"] for pt in r["scale_trajectory"] if pt["actual_n"] > 0]
        ds = [pt["d_eff"] for pt in r["scale_trajectory"] if pt["actual_n"] > 0]
        v = r["asymptotic_verdict"]
        col = v_cols.get(v, "#ffffff")
        lw = 2.1 if v == "ASYMPTOTIC 3D SURVIVOR" else 1.5 if r["is_control"] else 1.1
        alp = 0.95 if v == "ASYMPTOTIC 3D SURVIVOR" else 0.85 if r["is_control"] else 0.55
        ls = "--" if r["is_control"] else "-"
        lbl = v if v not in seen_lbl else None
        if lbl:
            seen_lbl.add(v)
        ax1.plot(ns, ds, color=col, lw=lw, alpha=alp, ls=ls, marker="o", ms=3.5, label=lbl)
    ax1.set_xscale("log")
    ax1.set_title("50× Asymptotic RG Dimension Flow d_eff(N)", color=txt_c, fontsize=10.4, fontweight="bold", pad=8)
    ax1.set_xlabel("Universe Vertex Count N (Log Scale: 320 → 16,000)", color=sub_c, fontsize=8.8)
    ax1.set_ylabel("Combinatorial Hausdorff Dimension d_eff", color=sub_c, fontsize=8.8)
    ax1.set_ylim(0.5, 4.4)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="upper left", fontsize=6.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Finite-Size vs. Asymptotic Dimension (d(320) vs d(16,000)) ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    ax2.plot([0.5, 4.5], [0.5, 4.5], color=sub_c, ls="--", lw=1.0, alpha=0.6, label="Scale-Invariant Line (d_inf = d_320)")
    ax2.axhspan(2.45, 3.65, color="#3fb950", alpha=0.08)
    for r in cands + ctrls:
        v = r["asymptotic_verdict"]
        col = v_cols.get(v, "#ffffff")
        mk = "*" if v == "ASYMPTOTIC 3D SURVIVOR" else "D" if r["is_control"] else "o"
        sz = 130 if v == "ASYMPTOTIC 3D SURVIVOR" else 55
        ax2.scatter([r["d_at_320"]], [min(4.4, r["d_at_max_scale"])], c=col, marker=mk, s=sz, edgecolors="#0d1117", lw=0.6, zorder=6)
        if v == "ASYMPTOTIC 3D SURVIVOR" or r["name"] in ("Wolfram_2D_Sheet", "Wolfram_Chain_1D"):
            offsets2 = {
                "HG_00517": (-58, -11),
                "HG_07046": (8, 3),
                "HG_07213": (6, 6),
                "HG_07841": (8, -6),
                "Wolfram_2D_Sheet": (8, -4),
                "Wolfram_Chain_1D": (8, -2),
            }
            ax2.annotate(
                r["name"].replace("Wolfram_", ""),
                (r["d_at_320"], min(4.4, r["d_at_max_scale"])),
                xytext=offsets2.get(r["name"], (6, 4)),
                textcoords="offset points",
                color=col,
                fontsize=7.2,
                fontweight="bold",
            )
    ax2.set_title("Falsification Gate: Finite-Size d(320) vs. Asymptotic d(16k)", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax2.set_xlabel("P3.2 Screening Dimension at N = 320", color=sub_c, fontsize=8.8)
    ax2.set_ylabel("Asymptotic Dimension at N = 16,000", color=sub_c, fontsize=8.8)
    ax2.set_xlim(0.7, 3.6)
    ax2.set_ylim(0.7, 4.5)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower right", fontsize=7.4, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Honest Continuum Verdict Breakdown (17 P3.2 Candidates) ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    order_v = sorted(vc.items(), key=lambda kv: kv[1], reverse=True)
    y3 = np.arange(len(order_v))
    vals3 = [kv[1] for kv in order_v]
    cols3 = [v_cols.get(kv[0], "#58a6ff") for kv in order_v]
    bars3 = ax3.barh(y3, vals3, height=0.55, color=cols3)
    for b, val in zip(bars3, vals3):
        pct = 100.0 * val / max(1, len(cands))
        ax3.text(val + 0.25, b.get_y() + b.get_height() / 2, f"{val} ({pct:.0f}%)", va="center", ha="left", color=txt_c, fontsize=8.3, fontweight="bold")
    ax3.set_title("50× Continuum-Limit Audit of 17 P3.2 Candidates", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax3.set_yticks(y3)
    ax3.set_yticklabels([kv[0] for kv in order_v], color=sub_c, fontsize=7.8)
    ax3.set_xlabel("Number of P3.2 Candidates (Total = 17)", color=sub_c, fontsize=8.6)
    ax3.set_xlim(0, max(vals3) * 1.38 if vals3 else 5)
    ax3.invert_yaxis()
    ax3.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax3.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): Radial Dimension Flatness d(r) at N = 16,000 ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    ax4.axhline(3.0, color="#ffd700", ls="--", lw=1.1, label="Exact d = 3.0")
    ax4.axhline(2.0, color="#58a6ff", ls=":", lw=1.0, label="Exact d = 2.0")
    show_r = (survivors[:4] if survivors else sorted(cands, key=lambda x: -x["d_at_max_scale"])[:4]) + [
        r for r in ctrls if r["name"] in ("Wolfram_2D_Sheet", "Wolfram_Chain_1D")
    ]
    pal4 = ["#ffd700", "#3fb950", "#39d353", "#56d364", "#a371f7", "#d2a8ff"]
    for idx4, r in enumerate(show_r):
        curve = r["scale_trajectory"][-1]["d_curve_r"]
        if curve:
            rs = np.arange(1, len(curve) + 1)
            ax4.plot(
                rs,
                curve,
                color=pal4[idx4 % len(pal4)],
                lw=2.1 if not r["is_control"] else 1.6,
                ls="--" if r["is_control"] else "-",
                marker="o",
                ms=4.0,
                label=f"{r['name'].replace('Wolfram_', '')} (d={r['d_at_max_scale']:.2f})",
            )
    ax4.set_title("Scale-Dependent Dimension Profile d(r) at N = 16,000", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax4.set_xlabel("Geodesic Ball Radius r", color=sub_c, fontsize=8.8)
    ax4.set_ylabel("Local Hausdorff Slope d(r)", color=sub_c, fontsize=8.8)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="best", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Exact Ollivier-Ricci Radial Curvature Well R(r) Around Topological Defects ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(panel_c)
    ax5.axhline(0.0, color="#ffd700", ls="--", lw=1.2, label="Ricci-Flat Euclidean Vacuum (R = 0)")
    grav_show = (survivors[:4] if survivors else sorted(cands, key=lambda x: -x["gravity"]["ricci_contrast_abs"])[:4]) + [
        r for r in ctrls if r["name"] == "Wolfram_2D_Sheet"
    ]
    pal5 = ["#ffd700", "#3fb950", "#58a6ff", "#f0883e", "#a371f7"]
    for idx5, r in enumerate(grav_show):
        prof = r["gravity"]["radial_ricci_profile"]
        cnts = r["gravity"]["radial_shell_counts"]
        valid_r = [i for i, c in enumerate(cnts) if c > 0]
        valid_v = [prof[i] for i in valid_r]
        if valid_r:
            ax5.plot(
                valid_r,
                valid_v,
                color=pal5[idx5 % len(pal5)],
                lw=2.2 if not r["is_control"] else 1.6,
                ls="--" if r["is_control"] else "-",
                marker="s",
                ms=5.0,
                label=f"{r['name'].replace('Wolfram_', '')} (ΔR={r['gravity']['ricci_contrast_abs']:.2f})",
            )
    ax5.set_title("Exact W₁ Ollivier-Ricci Curvature Well R(r) From Defect Core", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax5.set_xlabel("Geodesic Shell Distance r From Defect Core (r=0 → Bulk)", color=sub_c, fontsize=8.8)
    ax5.set_ylabel("Mean Scalar Ollivier-Ricci Curvature R(r)", color=sub_c, fontsize=8.8)
    ax5.set_xticks(range(6))
    ax5.tick_params(colors=sub_c, labelsize=8)
    ax5.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax5.legend(loc="best", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax5.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 6 (Bottom-Right): Geodesic Focusing ("Discrete Gravitational Lensing") Ratio ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    lens_pool = sorted(
        [r for r in (survivors if len(survivors) >= 3 else cands) if r["gravity"]["geodesic_flux_bulk_vacuum"] > 0],
        key=lambda x: -x["gravity"]["geodesic_lensing_ratio"],
    )[:7]
    for r in ctrls:
        if r["name"] in ("Wolfram_2D_Sheet", "Wolfram_Chain_1D"):
            lens_pool.append(r)
    y6 = np.arange(len(lens_pool))
    lvals = [r["gravity"]["geodesic_lensing_ratio"] for r in lens_pool]
    lcols = [v_cols.get(r["asymptotic_verdict"], "#58a6ff") for r in lens_pool]
    bars6 = ax6.barh(y6, lvals, height=0.58, color=lcols)
    ax6.axvline(1.0, color="#ffd700", ls="--", lw=1.2, label="Flat Unlensed Baseline (1.0×)")
    vmax6 = max(2.0, max(lvals)) if lvals else 2.0
    for b, r in zip(bars6, lens_pool):
        lv = r["gravity"]["geodesic_lensing_ratio"]
        ax6.text(
            lv + vmax6 * 0.02,
            b.get_y() + b.get_height() / 2,
            f"{lv:.2f}× (d={r['d_at_max_scale']:.2f})",
            va="center",
            ha="left",
            color=txt_c,
            fontsize=7.6,
            fontweight="bold",
        )
    ax6.set_title("Geodesic Focusing Around Defects vs. Bulk Vacuum", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax6.set_yticks(y6)
    ax6.set_yticklabels([r["name"].replace("Wolfram_", "") for r in lens_pool], color=sub_c, fontsize=7.9)
    ax6.set_xlabel("Defect-Shell / Bulk-Vacuum Shortest-Path Geodesic Flux Ratio", color=sub_c, fontsize=8.4)
    ax6.set_xlim(0, vmax6 * 1.38)
    ax6.invert_yaxis()
    ax6.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax6.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    ax6.legend(loc="lower right", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    out_png = out_dir / "57_physics_p33_continuum_gravity.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P3.3 Continuum & Ollivier-Ricci Gravity dashboard -> {out_png}")


if __name__ == "__main__":
    main()
