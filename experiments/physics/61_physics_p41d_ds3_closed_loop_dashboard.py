"""
VITA Level 4 Physics (P4.1D): Closed-Loop 25.5-Trillion Evolution Closing d_s -> 3.0 Dashboard
==============================================================================================
Reads outputs/physics/61_physics_p41d_ds3_closed_loop_summary.json produced by
src/physics/rust_ruliology/src/bin/vita_spacetime_ds3_evo.rs and generates a
6-panel dark-theme scientific dashboard showing before-vs-after closed-loop
progress from P4.1B Evo #1 toward true non-fractal 3D Euclidean physics:
  - outputs/physics/61_physics_p41d_ds3_closed_loop.png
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
    summary_path = out_dir / "61_physics_p41d_ds3_closed_loop_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing P4.1D summary JSON: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    hist = data["generation_history"]
    base = data["p41b_evo1_baseline"]
    top10 = data["top10_verified_10k"]
    best = top10[0]

    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"
    pal = ["#ffd700", "#3fb950", "#58a6ff", "#f0883e", "#a371f7"]

    fig = plt.figure(figsize=(19.2, 11.8), facecolor=bg_c)
    fig.suptitle(
        f"VITA Level 4 Physics (P4.1D): Leaf-Free 25.34-Trillion Closed-Loop Evolution Closing the Spectral Dimension (d_s → 3.0) Gap\n"
        f"{data['total_simulated']:,} Rules Simulated + {data['total_6law_oracles']:,} Oracles in {data['total_time_s']:.2f} s • "
        f"P4.1B Legacy (d_s={base['d_s']:.2f}, d_H={base['d_h']:.2f}) → DS3_Evo #1 (d_s={best['d_s']:.2f}, d_H={best['d_h']:.2f}, γ={best['wave_gamma']:.2f})",
        color=txt_c,
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.975, top=0.88, bottom=0.07, wspace=0.27, hspace=0.33)

    # --- Panel 1 (Top-Left): Closed-Loop Evolutionary Climb Across 18 Generations ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    gens = [h["generation"] for h in hist]
    ax1.plot(gens, [h["best_ds"] for h in hist], color="#ffd700", lw=2.3, marker="o", ms=4.0, label="Gen Best Spectral Dim d_s")
    ax1.plot(gens, [h["top12_mean_ds"] for h in hist], color="#3fb950", lw=2.1, marker="s", ms=3.5, label="Top-12 Mean d_s")
    ax1.axhline(3.0, color="#ffffff", ls="--", lw=1.2, label="Flat 3D Target (d_s = 3.0)")
    ax1.axhline(base["d_s"], color="#f85149", ls=":", lw=1.4, label=f"P4.1B Baseline (d_s = {base['d_s']:.2f})")
    ax1.set_title("Closed-Loop Climb of Spectral Dimension d_s (25.34T Leaf-Free)", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax1.set_xlabel("Evolutionary Generation", color=sub_c, fontsize=8.8)
    ax1.set_ylabel("Exact Heat-Kernel Spectral Dimension d_s", color=sub_c, fontsize=8.8)
    ax1.set_ylim(1.4, 3.6)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="lower right", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Spectral Dimension Curve d_s(tau) at N = 10,000 ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    ax2.axhline(3.0, color="#ffffff", ls="--", lw=1.3, label="Flat 3D Cubic Z³ Target (d_s ≈ 3.0)")
    if base["ds_curve"]:
        ax2.plot(
            np.arange(2, 2 + len(base["ds_curve"])),
            base["ds_curve"],
            color="#f85149",
            ls="--",
            lw=2.0,
            label=f"P4.1B Evo #1 Baseline (d_s={base['d_s']:.2f})",
        )
    for i, e in enumerate(top10[:4]):
        if e["ds_curve"]:
            ax2.plot(
                np.arange(2, 2 + len(e["ds_curve"])),
                e["ds_curve"],
                color=pal[i],
                lw=2.2 if i == 0 else 1.6,
                label=f"{e['label']} (d_s={e['d_s']:.2f}, d_H={e['d_h']:.2f})",
            )
    ax2.set_title("Closing the Gap: Spectral Dimension d_s(τ) at N = 10,000", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax2.set_xlabel("Diffusion Time τ (Exact Lazy Random Walk Steps)", color=sub_c, fontsize=8.8)
    ax2.set_ylabel("Spectral Dimension d_s(τ)", color=sub_c, fontsize=8.8)
    ax2.set_ylim(1.3, 3.8)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower right", fontsize=7.0, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Hausdorff d_H vs. Spectral d_s Plane (Escaping Fractal Reduction!) ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    ax3.plot([1.5, 3.8], [1.5, 3.8], color="#ffffff", ls="--", lw=1.1, alpha=0.65, label="Non-Fractal Manifold Line (d_s = d_H)")
    ax3.scatter([3.0], [3.12], c="#ffffff", marker="D", s=95, edgecolors="#0d1117", lw=0.8, zorder=9, label="Flat 3D Cubic Z³ (3.0, 3.12)")
    ax3.scatter([base["d_h"]], [base["d_s"]], c="#f85149", marker="X", s=125, edgecolors="#0d1117", lw=0.7, zorder=9, label=f"P4.1B Baseline ({base['d_h']:.2f}, {base['d_s']:.2f})")
    for i, e in enumerate(top10[:10]):
        ax3.scatter(
            [e["d_h"]],
            [e["d_s"]],
            c="#ffd700" if i == 0 else "#3fb950",
            marker="*" if i == 0 else "o",
            s=180 if i == 0 else 52,
            edgecolors="#0d1117",
            lw=0.6,
            zorder=8,
            label=f"P4.1D #1 ({e['d_h']:.2f}, {e['d_s']:.2f})" if i == 0 else ("P4.1D Top-10 Evolved" if i == 1 else None),
        )
    # Draw arrow from P4.1B baseline to P4.1D #1!
    ax3.annotate(
        "",
        xy=(best["d_h"], best["d_s"]),
        xytext=(base["d_h"], base["d_s"]),
        arrowprops=dict(arrowstyle="->", color="#ffd700", lw=1.8, ls="-"),
    )
    ax3.set_title("Escaping UV Dimensional Reduction: d_H vs. d_s Plane", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax3.set_xlabel("Geometric Hausdorff Dimension d_H (N = 10,000)", color=sub_c, fontsize=8.8)
    ax3.set_ylabel("Diffusion Spectral Dimension d_s (N = 10,000)", color=sub_c, fontsize=8.8)
    ax3.set_xlim(2.3, 3.65)
    ax3.set_ylim(1.5, 3.55)
    ax3.tick_params(colors=sub_c, labelsize=8)
    ax3.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax3.legend(loc="lower right", fontsize=6.9, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): Closing the Wave-Scattering Gap I_peak(r) ~ 1/r^gamma ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    rs = np.arange(1, 7, dtype=float)
    # Reference flat Z^3 slope line (gamma = 3.24) anchored at r=2
    if best["wave_peak_i"][1] > 1e-12:
        ref_y = best["wave_peak_i"][1] * (rs / 2.0) ** (-3.24)
        ax4.plot(rs, ref_y, color="#ffffff", ls="--", lw=1.6, label="Flat Z³ Slope Reference (γ = 3.24)")
    iv_b = np.array(base["wave_peak_i"], dtype=float)
    mb = iv_b > 1e-12
    ax4.plot(rs[mb], iv_b[mb], color="#f85149", ls="--", lw=2.0, marker="x", ms=4.5, label=f"P4.1B Baseline (γ={base['wave_gamma']:.2f}, R²={base['wave_r2']:.2f})")
    for i, e in enumerate(top10[:4]):
        iv = np.array(e["wave_peak_i"], dtype=float)
        m = iv > 1e-12
        ax4.plot(rs[m], iv[m], color=pal[i], lw=2.2 if i == 0 else 1.6, marker="o", ms=4.0, label=f"{e['label']} (γ={e['wave_gamma']:.2f}, R²={e['wave_r2']:.2f})")
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_title("Closing Wave Scattering: Symplectic Intensity I(r) ∝ 1/r^γ", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax4.set_xlabel("Geodesic Shell Radius r (Log Scale)", color=sub_c, fontsize=8.8)
    ax4.set_ylabel("Peak Wave Intensity I_peak(r) (Log Scale)", color=sub_c, fontsize=8.8)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="lower left", fontsize=6.9, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Direct Before-vs-After Null-Controlled Rule-Specific Geometry ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(panel_c)

    def _six_scores(e: dict) -> list[float]:
        s_ds = float(np.exp(-0.5 * ((e["d_s"] - 3.0) / 0.50) ** 2))
        s_dh = float(np.exp(-0.5 * ((e["d_h"] - 3.0) / 0.35) ** 2))
        s_inv = float(e.get("causal_inv", 1.0))
        s_lc = float(e.get("light_cone_r2", 0.0))
        s_ric = float(np.exp(-0.5 * (abs(e["ricci_bulk"]) / 0.16) ** 2))
        s_wav = float(e["wave_r2"] * np.exp(-0.5 * ((e["wave_gamma"] - 3.24) / 0.90) ** 2))
        return [s_ds, s_dh, s_inv, s_lc, s_ric, s_wav]

    sc_b = _six_scores(base)
    sc_n = _six_scores(best)
    lbl5 = ["3D Diff.\n(d_s→3)", "Geom.\n(d_H→3)", "Causal\nInv.", "Light Cone\n(R²)", "Ricci-Flat\n(|R|→0)", "Impulse\n(γ→3.24)"]
    x5 = np.arange(6)
    w5 = 0.35
    b1 = ax5.bar(x5 - w5 / 2, sc_b, width=w5, color="#f85149", alpha=0.85, label=f"Before: P4.1B Legacy (Fit={base['fitness_6law']:.2f})")
    b2 = ax5.bar(x5 + w5 / 2, sc_n, width=w5, color="#3fb950", alpha=0.95, label=f"After: DS3_Evo #1 (Fit={best['fitness_6law']:.2f})")
    for b, val in zip(b1, sc_b):
        ax5.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", color=sub_c, fontsize=7.0, fontweight="bold")
    for b, val in zip(b2, sc_n):
        ax5.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", color="#3fb950", fontsize=7.3, fontweight="bold")
    ax5.set_ylim(0.0, 1.18)
    ax5.set_xticks(x5)
    ax5.set_xticklabels(lbl5, color=sub_c, fontsize=7.6)
    ax5.set_ylabel("Rule-Specific Geometric Match (0 → 1)", color=sub_c, fontsize=8.8)
    ax5.set_title("Null-Controlled Impact: Before (P4.1B) vs. After (DS3_Evo #1)", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax5.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax5.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax5.legend(loc="upper right", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax5.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 6 (Bottom-Right): Top-10 Verified 10k Non-Fractal 3+1D Universes ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    y6 = np.arange(len(top10))
    fvals = [e["fitness_6law"] for e in top10]
    bars6 = ax6.barh(y6, fvals, height=0.58, color=["#ffd700"] + ["#3fb950"] * (len(top10) - 1))
    vmax6 = max(0.8, max(fvals))
    for b, e in zip(bars6, top10):
        ax6.text(
            e["fitness_6law"] + vmax6 * 0.02,
            b.get_y() + b.get_height() / 2,
            f"d_s={e['d_s']:.2f} | d_H={e['d_h']:.2f} | γ={e['wave_gamma']:.2f} | R={e['ricci_bulk']:+.2f}",
            va="center",
            ha="left",
            color=txt_c,
            fontsize=7.0,
            fontweight="bold",
        )
    ax6.set_xlim(0, vmax6 * 1.92)
    ax6.set_yticks(y6)
    ax6.set_yticklabels([e["label"] for e in top10], color=sub_c, fontsize=7.7)
    ax6.invert_yaxis()
    ax6.set_xlabel("6-Law Unified Non-Fractal 3+1D Fitness Score", color=sub_c, fontsize=8.5)
    ax6.set_title("Top-10 Verified 10k Evolved Non-Fractal 3+1D Universes", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax6.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax6.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    out_png = out_dir / "61_physics_p41d_ds3_closed_loop.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P4.1D Closed-Loop ds->3 dashboard -> {out_png}")


if __name__ == "__main__":
    main()
