"""
VITA Level 4 Physics (P4.1): 1,000,000-Universe 3+1D Spacetime & Causal Light-Cone Dashboard
============================================================================================
Reads outputs/physics/58_physics_p41_1m_spacetime_4d_summary.json produced by
src/physics/rust_ruliology/src/bin/vita_spacetime_1m.rs and generates a 6-panel
dark-theme scientific dashboard:
  - outputs/physics/58_physics_p41_1m_spacetime_4d.png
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
    summary_path = out_dir / "58_physics_p41_1m_spacetime_4d_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing P4.1 summary JSON: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    fc = data["funnel_counts"]
    top12 = data["top_12_4d_spacetime_universes"]
    ctrls = data["canonical_controls"]
    scat = data["all_asymptotic_3d_scatter"]

    print(
        f"Loaded P4.1 1,000,000-Universe 3+1D Scan ({data['total_time_s']:.2f} s total | "
        f"Stage 1: {data['stage1_rules_per_sec']:,.0f} rules/sec)"
    )
    print(
        f"  Funnel: 1,000,000 -> {fc['stage1_causal_3d_survivors']:,} Stage-1 -> "
        f"{fc['stage2_asymptotic_3d_survivors']:,} Asymp 3D -> {fc['stage2_ricci_flat_3d_vacua']:,} Ricci-Flat 3D Vacua"
    )

    # -----------------------------------------------------------------------
    # 6-Panel Dark-Theme Scientific Dashboard
    # -----------------------------------------------------------------------
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    fig = plt.figure(figsize=(19.0, 11.8), facecolor=bg_c)
    fig.suptitle(
        f"VITA Level 4 Physics (P4.1): 1,000,000-Universe 3+1D Spacetime Telescope — Ricci-Flat 3D Vacua, Light Cones & Two-Defect Gravity\n"
        f"1,000,000 Wolfram Hypergraphs Screened in {data['stage1_time_s']:.2f} s ({data['stage1_rules_per_sec']:,.0f} rules/s) • "
        f"{fc['stage2_asymptotic_3d_survivors']:,} Asymptotic 3D Manifolds • {fc['stage2_ricci_flat_3d_vacua']:,} Ricci-Flat 3D Vacua (|R_bulk| ≤ 0.12)",
        color=txt_c,
        fontsize=13.4,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.095, right=0.975, top=0.88, bottom=0.07, wspace=0.28, hspace=0.33)

    # --- Panel 1 (Top-Left): 1,000,000-Universe Log-Scale Survival Funnel ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    f_labels = [
        "All Rules Screened\n(Stage 1)",
        "2D Manifolds\n(N = 280)",
        "Hub / Blowups &\n1D / Dead Rejected",
        "Causal-Invariant 3D\n(Stage 1, N = 280)",
        "Asymptotic 3D\n(50× Scale, N = 16k)",
        "Ricci-Flat 3D Vacua\n(|R_bulk| ≤ 0.12)",
    ]
    f_vals = [
        fc["total_rules_screened"],
        fc["manifold_2d"],
        fc["degenerate_dead"] + fc["filament_1d"] + fc["hub_or_blowup"],
        max(1, fc["stage1_causal_3d_survivors"]),
        max(1, fc["stage2_asymptotic_3d_survivors"]),
        max(1, fc["stage2_ricci_flat_3d_vacua"]),
    ]
    f_cols = ["#8b949e", "#58a6ff", "#f85149", "#a371f7", "#3fb950", "#ffd700"]
    y1 = np.arange(len(f_labels))
    bars1 = ax1.barh(y1, f_vals, height=0.58, color=f_cols)
    ax1.set_xscale("log")
    for b, val in zip(bars1, f_vals):
        pct = 100.0 * val / float(fc["total_rules_screened"])
        pct_s = f"{pct:.1f}%" if pct >= 0.1 else f"{pct:.3f}%"
        ax1.text(val * 1.25, b.get_y() + b.get_height() / 2, f"{val:,} ({pct_s})", va="center", ha="left", color=txt_c, fontsize=7.9, fontweight="bold")
    ax1.set_xlim(1, 5e7)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(f_labels, color=sub_c, fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Number of Discrete Universes (Log Scale)", color=sub_c, fontsize=8.8)
    ax1.set_title("1,000,000-Universe Quantum-Gravity Funnel", color=txt_c, fontsize=10.4, fontweight="bold", pad=8)
    ax1.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax1.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): All Asymptotic 3D Survivors — d_inf vs Exact W_1 Bulk Ricci Curvature ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    ax2.axhspan(-0.12, 0.12, color="#ffd700", alpha=0.09, label="Ricci-Flat Vacuum Band (|R_bulk| ≤ 0.12)")
    ax2.axhline(0.0, color="#ffd700", ls="--", lw=1.2)
    ax2.axvline(3.0, color="#3fb950", ls="--", lw=1.1, alpha=0.8)
    if scat:
        s_arr = np.array(scat, dtype=np.float64)
        sc2 = ax2.scatter(
            s_arr[:, 0],
            s_arr[:, 1],
            c=np.clip(s_arr[:, 2], 0.0, 0.7),
            cmap="viridis",
            s=18,
            alpha=0.72,
            edgecolors="none",
        )
        cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.042, pad=0.02)
        cb2.ax.tick_params(colors=sub_c, labelsize=7.5)
        cb2.set_label("Defect Curvature Contrast |ΔR|", color=sub_c, fontsize=7.8)
    for idx_t, r in enumerate(top12[:4]):
        ax2.scatter([r["d_inf"]], [r["ricci_bulk"]], c="#ffd700", marker="*", s=160 if idx_t == 0 else 105, edgecolors="#0d1117", lw=0.6, zorder=8)
    ax2.set_title(f"All {len(scat):,} Asymptotic 3D Manifolds: Dimension vs. Bulk Ricci", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax2.set_xlabel("Asymptotic Hausdorff Dimension d_inf (N = 16,000)", color=sub_c, fontsize=8.8)
    ax2.set_ylabel("Exact W₁ Bulk Vacuum Ricci Curvature R_bulk", color=sub_c, fontsize=8.8)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower right", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Scale-Invariant Dimension Flatness d(r) at N = 16,000 ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    ax3.axhline(3.0, color="#ffd700", ls="--", lw=1.2, label="Exact 3D Space (d = 3.0)")
    ax3.axhline(2.0, color="#58a6ff", ls=":", lw=1.0)
    pal3 = ["#ffd700", "#3fb950", "#39d353", "#58a6ff", "#f0883e"]
    for i, r in enumerate(top12[:5]):
        dc = r["d_curve_r"]
        if dc:
            ax3.plot(
                np.arange(1, len(dc) + 1),
                dc,
                color=pal3[i],
                lw=2.1 if i < 2 else 1.5,
                marker="o",
                ms=3.6,
                label=f"#{i+1} {r['name']} (d={r['d_inf']:.2f}, R={r['ricci_bulk']:+.2f})",
            )
    for r in ctrls:
        if r["name"] in ("Wolfram_2D_Sheet", "Wolfram_Chain_1D") and r["d_curve_r"]:
            dc = r["d_curve_r"]
            ax3.plot(
                np.arange(1, len(dc) + 1),
                dc,
                color="#a371f7" if "2D" in r["name"] else "#d2a8ff",
                lw=1.5,
                ls="--",
                label=f"{r['name'].replace('Wolfram_', '')} (d={r['d_inf']:.2f})",
            )
    ax3.set_title("Scale-Invariant 3D Dimension Plateau d(r) at N = 16,000", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax3.set_xlabel("Geodesic Ball Radius r", color=sub_c, fontsize=8.8)
    ax3.set_ylabel("Local Hausdorff Slope d(r)", color=sub_c, fontsize=8.8)
    ax3.tick_params(colors=sub_c, labelsize=8)
    ax3.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax3.legend(loc="lower right", fontsize=6.9, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): 4D Causal Light Cones r_front(t) Across Time t = 0..6 ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    ts = np.arange(7)
    # Show top radiating 3D universes (c > 0) + 1 shielded/gapped vacuum (#2) + 2D_Sheet control (avoid 1D chain y-scale blowup!)
    radiating_3d = [r for r in top12 if r["dynamics_4d"]["speed_of_light_c"] > 0.5][:4]
    if len(top12) > 1 and top12[1] not in radiating_3d:
        radiating_3d.append(top12[1])
    for i, r in enumerate(radiating_3d[:5]):
        d4 = r["dynamics_4d"]
        ax4.plot(
            ts,
            d4["light_cone_front_r"],
            color=pal3[i],
            lw=2.2 if r["name"] == top12[0]["name"] else 1.6,
            marker="o",
            ms=4.3,
            label=f"{r['name']} (c={d4['speed_of_light_c']:.2f}, R²={d4['light_cone_linearity_r2']:.2f})",
        )
    for r in ctrls:
        if r["name"] == "Wolfram_2D_Sheet":
            d4 = r["dynamics_4d"]
            ax4.plot(
                ts,
                d4["light_cone_front_r"],
                color="#a371f7",
                lw=1.6,
                ls="--",
                marker="s",
                ms=3.8,
                label=f"2D_Sheet (c={d4['speed_of_light_c']:.2f}, R²={d4['light_cone_linearity_r2']:.2f})",
            )
    ax4.set_title("4D Causal Light Cones: Perturbation Front r(t) = c·t", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax4.set_xlabel("Discrete Time Step t (Rewrite Generations)", color=sub_c, fontsize=8.8)
    ax4.set_ylabel("Max Causal Ripple Radius r_front(t) (Hops)", color=sub_c, fontsize=8.8)
    ax4.set_xticks(ts)
    ax4.set_ylim(-0.5, 22.0)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="upper left", fontsize=7.0, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Exact W_1 Ollivier-Ricci Curvature Well Around Defects on Top Ricci-Flat 3D Vacua ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(panel_c)
    ax5.axhline(0.0, color="#ffd700", ls="--", lw=1.3, label="Exact Ricci-Flat Vacuum (R = 0)")
    for i, r in enumerate(top12[:5]):
        prof = r["radial_ricci"]
        # Plot up to last non-zero or shell 3
        rs = np.arange(len(prof))
        ax5.plot(
            rs[:5],
            prof[:5],
            color=pal3[i],
            lw=2.1 if i < 2 else 1.5,
            marker="s",
            ms=4.5,
            label=f"#{i+1} {r['name']} (R_core={r['ricci_core']:+.2f}→{r['ricci_bulk']:+.2f})",
        )
    ax5.set_title("Ollivier-Ricci Curvature Well R(r) → Ricci-Flat 3D Vacuum", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax5.set_xlabel("Geodesic Shell Distance r From Defect Core (r=0 → Bulk)", color=sub_c, fontsize=8.8)
    ax5.set_ylabel("Exact W₁ Scalar Ollivier-Ricci Curvature R(r)", color=sub_c, fontsize=8.8)
    ax5.set_xticks(range(5))
    ax5.tick_params(colors=sub_c, labelsize=8)
    ax5.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax5.legend(loc="best", fontsize=6.9, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax5.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 6 (Bottom-Right): Controlled Two-Defect Metric Interaction Δd_grav & Defect Persistence ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    show6 = top12[:8] + [r for r in ctrls if r["name"] in ("Wolfram_2D_Sheet", "Wolfram_Chain_1D")]
    y6 = np.arange(len(show6))
    dgs = [r["dynamics_4d"]["two_defect_delta_grav"] * 100.0 for r in show6] # percent contraction/expansion
    cols6 = ["#3fb950" if v <= -2.5 else "#f85149" if v >= 2.5 else "#8b949e" for v in dgs]
    bars6 = ax6.barh(y6, dgs, height=0.58, color=cols6)
    ax6.axvline(0.0, color="#ffd700", ls="--", lw=1.2)
    xlim_m = max(14.0, max(abs(v) for v in dgs) * 2.05)
    for b, r, v in zip(bars6, show6, dgs):
        pers = r["dynamics_4d"]["defect_persistence_5step"] * 100.0
        off = xlim_m * 0.03 if v >= 0 else -xlim_m * 0.03
        ha = "left" if v >= 0 else "right"
        ax6.text(v + off, b.get_y() + b.get_height() / 2, f"{v:+.1f}% (pers {pers:.0f}%)", va="center", ha=ha, color=txt_c, fontsize=7.2, fontweight="bold")
    ax6.set_xlim(-xlim_m, xlim_m)
    ax6.set_yticks(y6)
    ax6.set_yticklabels([r["name"].replace("Wolfram_", "") for r in show6], color=sub_c, fontsize=7.8)
    ax6.invert_yaxis()
    ax6.set_xlabel("Two-Defect Geodesic Shift Δd_grav (%) [← Contraction | Expansion →]", color=sub_c, fontsize=8.2)
    ax6.set_title("Controlled Two-Defect Interaction vs. Empty Vacuum", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax6.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax6.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    out_png = out_dir / "58_physics_p41_1m_spacetime_4d.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P4.1 1,000,000-universe 3+1D dashboard -> {out_png}")


if __name__ == "__main__":
    main()
