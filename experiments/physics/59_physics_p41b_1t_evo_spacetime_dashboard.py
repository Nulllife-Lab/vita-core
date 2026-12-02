"""
VITA Level 4 Physics (P4.1B): 2.26-Trillion 3-Edge Hypergraph Evolutionary 3+1D Dashboard
=========================================================================================
Reads outputs/physics/59_physics_p41b_1t_evo_spacetime_summary.json produced by
src/physics/rust_ruliology/src/bin/vita_spacetime_1t_evo.rs and generates a 6-panel
dark-theme scientific dashboard:
  - outputs/physics/59_physics_p41b_1t_evo_spacetime.png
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
    summary_path = out_dir / "59_physics_p41b_1t_evo_spacetime_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing P4.1B summary JSON: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    hist = data["generation_history"]
    g0_top = data["gen0_top12_random_baseline"]
    evo_top = data["top12_evolved_16k_verified"]

    print(
        f"Loaded P4.1B 2.26-Trillion Evo ({data['total_time_s']:.2f} s | "
        f"Alg Pruning: {data['algebraic_pruned_pct']:.1f}% at {data['algebraic_speed_rules_per_sec']/1e6:.1f}M/s)"
    )
    print(f"  Evolutionary Top-16 Lift: {data['evolutionary_top16_lift']:.2f}x ({data['gen0_top16_mean']:.4f} -> {data['gen_final_top16_mean']:.4f})")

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
        f"VITA Level 4 Physics (P4.1B): 2.26-Trillion (2.26×10¹²) 3-Edge Hypergraph Evolutionary 3+1D Spacetime Hunter\n"
        f"Exact O(1) Algebraic Pruning ({data['algebraic_pruned_pct']:.1f}% Pruned at {data['algebraic_speed_rules_per_sec']/1e6:.1f}M/s) • "
        f"{data['total_evo_rules_simulated']:,} Simulated + {data['total_4d_oracle_evaluations']:,} Full 4D Oracles in {data['total_time_s']:.1f} s • "
        f"Top-16 Lift: {data['evolutionary_top16_lift']:.2f}×",
        color=txt_c,
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.975, top=0.88, bottom=0.07, wspace=0.27, hspace=0.33)
    pal5 = ["#ffd700", "#3fb950", "#58a6ff", "#f0883e", "#a371f7"]

    # --- Panel 1 (Top-Left): Multi-Island Evolutionary Climb Inside 2.26 Trillion Space ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    gens = [h["generation"] for h in hist]
    ax1.plot(gens, [h["best_fitness_4d"] for h in hist], color="#ffd700", lw=2.3, marker="o", ms=4.2, label="Generation Best 4D Score")
    ax1.plot(gens, [h["top16_mean_fitness_4d"] for h in hist], color="#3fb950", lw=2.1, marker="s", ms=3.8, label="Top-16 Elite Mean 4D Score")
    ax1.axhline(data["gen0_top16_mean"], color="#f85149", ls="--", lw=1.2, label=f"Gen-0 Random Baseline ({data['gen0_top16_mean']:.3f})")
    ax1.text(
        0.97,
        0.10,
        f"2.26×10¹² Space O(1) Filter:\n{data['algebraic_pruned_pct']:.1f}% Pruned Pre-Sim\n({data['algebraic_speed_rules_per_sec']/1e6:.1f}M rules/sec)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        color="#ffd700",
        fontsize=7.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg_c, edgecolor="#ffd700", alpha=0.92),
    )
    ax1.set_title("Evolutionary 3+1D Discovery Curve (2.26T Space)", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax1.set_xlabel("Evolutionary Generation (Gen 0 = 16,384 Random Baseline)", color=sub_c, fontsize=8.6)
    ax1.set_ylabel("Unified 4D Quantum-Gravity Fitness Score", color=sub_c, fontsize=8.8)
    ax1.set_ylim(0.0, max(0.95, max(h["best_fitness_4d"] for h in hist) * 1.12))
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="upper left", fontsize=7.3, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Gen-0 Random vs. Gen-15 Evolved (16k-Verified) Across All 4 Pillars ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)

    def _pillar_means(entries: list[dict]) -> list[float]:
        if not entries:
            return [0.0, 0.0, 0.0, 0.0]
        p_dim = float(np.mean([np.exp(-0.5 * ((e["d_inf"] - 3.0) / 0.28) ** 2) for e in entries]))
        p_ric = float(np.mean([np.exp(-0.5 * (abs(e["ricci_bulk"]) / 0.13) ** 2) for e in entries]))
        p_cone = float(np.mean([e["light_cone_r2"] for e in entries]))
        p_pers = float(np.mean([e["defect_persistence"] for e in entries]))
        return [p_dim, p_ric, p_cone, p_pers]

    m_g0 = _pillar_means(g0_top[:10])
    m_ev = _pillar_means(evo_top[:10])
    p_lbls = ["3D Flatness\n(d → 3.00)", "Ricci-Flat\nVacuum (R→0)", "4D Light-Cone\nLinearity (R²)", "5-Step Knot\nPersistence"]
    x2 = np.arange(4)
    w2 = 0.34
    b_g0 = ax2.bar(x2 - w2 / 2, m_g0, width=w2, color="#f85149", alpha=0.85, label="Gen-0 Random Top-10")
    b_ev = ax2.bar(x2 + w2 / 2, m_ev, width=w2, color="#3fb950", alpha=0.92, label="Evolved Top-10 (N=16k Verified)")
    for b, val in zip(b_g0, m_g0):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", color=sub_c, fontsize=7.6, fontweight="bold")
    for b, val in zip(b_ev, m_ev):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", color="#3fb950", fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_lbls, color=sub_c, fontsize=8.0)
    ax2.set_ylabel("Normalized Pillar Score (0 → 1)", color=sub_c, fontsize=8.8)
    ax2.set_title("Random Search vs. Evolved Laws Across All 4 Pillars", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax2.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax2.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="upper right", fontsize=7.4, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Scale-Invariant 3D Dimension Plateau d(r) at N = 16,000 ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    ax3.axhline(3.0, color="#ffd700", ls="--", lw=1.2, label="Exact 3D Space (d = 3.0)")
    ax3.axhline(2.0, color="#58a6ff", ls=":", lw=1.0)
    for i, e in enumerate(evo_top[:5]):
        dc = e["d_curve_r"]
        if dc:
            ax3.plot(
                np.arange(1, len(dc) + 1),
                dc,
                color=pal5[i],
                lw=2.2 if i < 2 else 1.5,
                marker="o",
                ms=3.8,
                label=f"Evo #{i+1} (d={e['d_inf']:.2f}±{e['d_std']:.2f}, maxD={e['max_deg']})",
            )
    ax3.set_title("16,000-Vertex Asymptotic 3D Plateau d(r) — Top-5 Evolved", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax3.set_xlabel("Geodesic Ball Radius r", color=sub_c, fontsize=8.8)
    ax3.set_ylabel("Local Hausdorff Slope d(r)", color=sub_c, fontsize=8.8)
    ax3.tick_params(colors=sub_c, labelsize=8)
    ax3.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax3.legend(loc="lower right", fontsize=7.0, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): 4D Causal Light Cones r_front(t) Across Time t = 0..6 ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    ts = np.arange(7)
    for i, e in enumerate(evo_top[:5]):
        ax4.plot(
            ts,
            e["light_cone_front_r"],
            color=pal5[i],
            lw=2.2 if i < 2 else 1.6,
            marker="o",
            ms=4.2,
            label=f"Evo #{i+1} (c={e['speed_of_light_c']:.2f}, R²={e['light_cone_r2']:.2f})",
        )
    ax4.set_title("Evolved 4D Causal Light Cones: Linear Ripple r(t) = c·t", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax4.set_xlabel("Discrete Time Step t (3-Edge Rewrite Generations)", color=sub_c, fontsize=8.8)
    ax4.set_ylabel("Max Causal Ripple Radius r_front(t) (Hops)", color=sub_c, fontsize=8.8)
    ax4.set_xticks(ts)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="upper left", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Exact W_1 Ollivier-Ricci Curvature Well R(r) -> R = 0 Vacuum ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(panel_c)
    ax5.axhline(0.0, color="#ffd700", ls="--", lw=1.3, label="Exact Ricci-Flat Vacuum (R = 0)")
    for i, e in enumerate(evo_top[:5]):
        prof = e["radial_ricci"]
        rs = np.arange(len(prof))
        ax5.plot(
            rs,
            prof,
            color=pal5[i],
            lw=2.2 if i < 2 else 1.5,
            marker="s",
            ms=4.5,
            label=f"Evo #{i+1} (R_core={e['ricci_core']:+.2f}→{e['ricci_bulk']:+.2f})",
        )
    ax5.set_title("Exact W₁ Ollivier-Ricci Well R(r) → Ricci-Flat 3D Vacuum", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax5.set_xlabel("Geodesic Shell Distance r From Defect Core (r=0 → Bulk)", color=sub_c, fontsize=8.8)
    ax5.set_ylabel("Exact W₁ Scalar Ollivier-Ricci Curvature R(r)", color=sub_c, fontsize=8.8)
    ax5.set_xticks(range(5))
    ax5.tick_params(colors=sub_c, labelsize=8)
    ax5.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax5.legend(loc="lower right", fontsize=7.0, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax5.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 6 (Bottom-Right): 12-Pair Controlled Two-Defect Interaction Δd_grav (%) ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    show6 = evo_top[:10]
    y6 = np.arange(len(show6))
    dgs = [e["two_defect_delta_grav"] * 100.0 for e in show6]
    cols6 = ["#3fb950" if v <= -2.5 else "#f85149" if v >= 2.5 else "#8b949e" for v in dgs]
    bars6 = ax6.barh(y6, dgs, height=0.58, color=cols6)
    ax6.axvline(0.0, color="#ffd700", ls="--", lw=1.2)
    xlim_m = max(14.0, max(abs(v) for v in dgs) * 2.15) if dgs else 15.0
    for b, e, v in zip(bars6, show6, dgs):
        pers = e["defect_persistence"] * 100.0
        off = xlim_m * 0.03 if v >= 0 else -xlim_m * 0.03
        ha = "left" if v >= 0 else "right"
        ax6.text(v + off, b.get_y() + b.get_height() / 2, f"{v:+.1f}% (pers {pers:.0f}%)", va="center", ha=ha, color=txt_c, fontsize=7.2, fontweight="bold")
    ax6.set_xlim(-xlim_m, xlim_m)
    ax6.set_yticks(y6)
    ax6.set_yticklabels([f"Evo #{i+1} (Fit={e['fitness_4d']:.2f})" for i, e in enumerate(show6)], color=sub_c, fontsize=7.5)
    ax6.invert_yaxis()
    ax6.set_xlabel("12-Pair Geodesic Shift Δd_grav (%) [← Contraction | Expansion →]", color=sub_c, fontsize=8.2)
    ax6.set_title("12-Pair Controlled Two-Defect Interaction (N=16k Winners)", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax6.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax6.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    out_png = out_dir / "59_physics_p41b_1t_evo_spacetime.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P4.1B 2.26-Trillion Evolutionary 3+1D dashboard -> {out_png}")


if __name__ == "__main__":
    main()
