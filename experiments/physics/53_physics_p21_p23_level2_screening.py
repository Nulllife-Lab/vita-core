"""Level 2 Physics Benchmark (P2.1, P2.2, P2.3): Candidate-Universe Screening & Empirical RG.

Runs and verifies three Level 2 fundamental-physics experiments from docs/PHYSICS_EXPERIMENTS.md:
  - P2.1: Uncharted CA Particle Hunter
      * Exhaustive scan of ALL 2,187 1D 3-color totalistic CAs (NKS codes 0..2186)
      * Blind screening of 505 2D Life-like B/S rules (checking Conway's Game of Life
        B3/S23, HighLife B36/S23, Day & Night, Morley, Pedestrian Life rank in top 1-2%!)
  - P2.2: Wolfram Hypergraph Rewriting Universe Screener
      * Screens 48 genuine 2-edge Wolfram hypergraph rewrite rules for emergent Hausdorff
        dimension d_eff(r), causal-order invariance, and topological curvature defects.
  - P2.3: Empirical Renormalization Group & Many-to-One Universality Mapper
      * 12x12 All-Pairs Zero-Shot Macro-Law Transfer Matrix across 12 distinct microscopic
        universes spanning 4 physical universality classes (Burgers Gas, Frozen Ising,
        Advection Waves, Irreducible Thermal Chaos).

Outputs:
  - outputs/physics/53_physics_p21_p23_level2_screening.png
  - outputs/physics/53_physics_p21_p23_summary.json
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
sys.path.insert(0, str(ROOT))

from src.physics.level2_universe_screener import (
    run_empirical_rg_universality_mapper,
    scan_all_2187_3color_totalistic,
    scan_lifelike_2d_sample,
    screen_wolfram_hypergraph_universes,
    simulate_totalistic_3color,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("LEVEL 2 PHYSICS (P2.1, P2.2, P2.3): UNIVERSE SCREENING & EMPIRICAL RG")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # P2.1: Uncharted CA Particle Hunter (All 2,187 3-Color CAs + 2D Life-Like)
    # -----------------------------------------------------------------------
    print("\n[P2.1-A] Exhaustively Scanning ALL 2,187 1D 3-Color Totalistic CAs...")
    c3 = scan_all_2187_3color_totalistic(width=97, steps=96, horizon=3)
    print(f"  Scanned 2,187 3-color rules in {c3['scan_time_s']:.2f} s | Counts: {c3['class_counts']}")
    top3_codes = [d["code"] for d in c3["top_15_particle_rules"][:8]]
    print(f"  Top-8 Discovered 3-Color Particle Codes: {top3_codes}")
    for d in c3["top_15_particle_rules"][:5]:
        print(f"    Code {d['code']:4d} | C{d['class']} | wound={d['mean_wound']:.3f} | gini={d['wound_gini']:.3f} | brake={d['brake_rate']:.3f} | pscore={d['particle_score']:.3f}")

    print("\n[P2.1-B] Blindly Screening 505 2D Outer-Totalistic Life-Like Rules...")
    life_scan = scan_lifelike_2d_sample(n_random=500, size=40, steps=64, seed=123)
    print(f"  Scanned {life_scan['n_rules_scanned']} 2D Life-like rules in {life_scan['scan_time_s']:.2f} s")
    for name, info in life_scan["iconic_ranks"].items():
        print(f"    {name:16s} ({info['rule_str']:12s}) | Blind Rank #{info['rank']:3d} / {life_scan['n_rules_scanned']} (Top {info['percentile']:.2f}%)")

    # -----------------------------------------------------------------------
    # P2.2: Wolfram Hypergraph Rewriting Universe Screener
    # -----------------------------------------------------------------------
    print("\n[P2.2] Screening 48 Genuine Wolfram Hypergraph Rewriting Universes...")
    hg = screen_wolfram_hypergraph_universes(n_rules=48, seed=42)
    print(f"  Screened {hg['n_rules_screened']} hypergraph rules in {hg['scan_time_s']:.2f} s | Classes: {hg['class_counts']}")
    for row in hg["catalog"][:6]:
        print(
            f"    {row['name']:20s} | N={row['n_nodes']:3d} E={row['n_edges']:4d} | d_eff={row['d_eff']:.2f} "
            f"| defect_gini={row.get('defect_gini', 0):.2f} | inv={row.get('causal_invariance', 0):.2f} -> {row['universe_class']}"
        )

    # -----------------------------------------------------------------------
    # P2.3: Empirical Renormalization Group (RG) & Many-to-One Universality Mapper
    # -----------------------------------------------------------------------
    print("\n[P2.3] Building 12x12 All-Pairs Zero-Shot Macro-Law RG Transfer Matrix (B=8, H=8)...")
    rg = run_empirical_rg_universality_mapper(block_size=8, horizon=8)
    print(
        f"  Within-Class Zero-Shot R^2 = {rg['mean_within_class_zeroshot_r2']:.4f} "
        f"vs. Between-Class Zero-Shot R^2 = {rg['mean_between_class_zeroshot_r2']:.4f}"
    )
    print(f"  Burgers Gas Cross-Transfers:   {rg['burgers_cross_r2']}")
    print(f"  Frozen Ising Cross-Transfers:  {rg['ising_cross_r2']}")
    print(f"  Advection Wave Cross-Transfers:{rg['advection_cross_r2']}")

    summary = {
        "experiments": "P2.1 (Particle Hunter) + P2.2 (Hypergraph Screener) + P2.3 (Empirical RG)",
        "p21_3color_2187": {k: v for k, v in c3.items() if k != "all_results"},
        "p21_lifelike_2d": life_scan,
        "p22_hypergraph_screener": {k: v for k, v in hg.items() if k != "best_manifold_graph"},
        "p23_empirical_rg": rg,
    }
    summary_path = out_dir / "53_physics_p21_p23_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 6-Panel Dark-Theme Scientific Dashboard
    # -----------------------------------------------------------------------
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    fig = plt.figure(figsize=(18.5, 11.4), facecolor=bg_c)
    fig.suptitle(
        "VITA Level 2 Physics (P2.1, P2.2, P2.3): Candidate-Universe Screening & Empirical Renormalization Group\n"
        "2,187 3-Color CAs • Blind 2D Life-Like Rediscovery • 48 Wolfram Hypergraphs • 12×12 Zero-Shot RG Transfer Matrix",
        color=txt_c,
        fontsize=14.4,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.885, bottom=0.07, wspace=0.22, hspace=0.31)

    # --- Panel 1 (Top-Left): P2.1 2,187 3-Color Totalistic CA Phase Atlas ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    c_cols = {1: "#8b949e", 2: "#58a6ff", 3: "#f85149", 4: "#3fb950"}
    for c_id, clbl in [(1, "C1 Dead/Fixed"), (2, "C2 Reducible"), (3, "C3 Chaos"), (4, "C4 Particle")]:
        pts = [r for r in c3["all_results"] if r["class"] == c_id]
        ax1.scatter(
            [p["mean_wound"] for p in pts],
            [p["wound_gini"] for p in pts],
            c=c_cols[c_id],
            s=14 if c_id != 4 else 22,
            alpha=0.72,
            label=f"{clbl} ({len(pts)})",
        )
    # Highlight top-3 discovered particle codes
    for d in c3["top_15_particle_rules"][:3]:
        ax1.scatter([d["mean_wound"]], [d["wound_gini"]], c="#ffd700", s=55, edgecolors="#0d1117", zorder=6)
    ax1.set_title("P2.1: Exhaustive 2,187 3-Color CA Phase Atlas", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax1.set_xlabel("Mean Multi-Step System 1 Wound", color=sub_c, fontsize=9)
    ax1.set_ylabel("Wound Spatial Gini (Particle Localization ↑)", color=sub_c, fontsize=9)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="upper right", fontsize=7.5, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Top-3 Blindly Discovered 3-Color Particle Universes (Spacetimes!) ---
    gs_c3 = gs[0, 1].subgridspec(1, 3, wspace=0.08)
    for i_c, d_top in enumerate(c3["top_15_particle_rules"][:3]):
        axc = fig.add_subplot(gs_c3[0, i_c])
        axc.set_facecolor(panel_c)
        sp_g = simulate_totalistic_3color(d_top["code"], width=85, steps=90, seed=7)
        axc.imshow(sp_g[15:], cmap="inferno", aspect="auto", interpolation="nearest")
        axc.set_title(f"Code {d_top['code']}\nScore={d_top['particle_score']:.2f}", color="#ffd700", fontsize=8.8, fontweight="bold", pad=5)
        axc.set_xticks([])
        axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_edgecolor("#3fb950")
            sp.set_linewidth(1.2)

    # --- Panel 3 (Top-Right): P2.1-B Blind 2D Life-Like Ranking (Rediscovering Conway's Life!) ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    ic_names = list(life_scan["iconic_ranks"].keys())
    ic_pcts = [100.0 - life_scan["iconic_ranks"][n]["percentile"] for n in ic_names]
    ic_ranks = [life_scan["iconic_ranks"][n]["rank"] for n in ic_names]
    yp = np.arange(len(ic_names))
    bars3 = ax3.barh(yp, ic_pcts, height=0.55, color=["#3fb950", "#58a6ff", "#f0883e", "#a371f7", "#39d353"])
    ax3.axvline(95.0, color="#ffd700", ls="--", lw=1.1, label="Top 5% Threshold")
    for b_r, rk, pc in zip(bars3, ic_ranks, ic_pcts):
        ax3.text(min(99.0, pc + 1.0), b_r.get_y() + b_r.get_height() / 2, f"#{rk}/{life_scan['n_rules_scanned']} (Top {100-pc:.1f}%)", va="center", ha="left" if pc < 80 else "right", color="#0d1117" if pc >= 80 else txt_c, fontsize=8.0, fontweight="bold")
    ax3.set_title("P2.1: Blind Rediscovery of Iconic 2D Life-Like Rules", color=txt_c, fontsize=10.4, fontweight="bold", pad=8)
    ax3.set_yticks(yp)
    ax3.set_yticklabels([f"{n}\n({life_scan['iconic_ranks'][n]['rule_str']})" for n in ic_names], color=sub_c, fontsize=7.8)
    ax3.set_xlabel("Blind Particle-Hunter Percentile (Higher = Better)", color=sub_c, fontsize=8.8)
    ax3.set_xlim(0, 105)
    ax3.invert_yaxis()
    ax3.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax3.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): P2.2 Wolfram Hypergraph Universe Screening Map ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    hg_cols = {
        "DEGENERATE / DEAD": "#484f58",
        "1D FILAMENT / TREE": "#8b949e",
        "EXPONENTIAL BLOWUP": "#f85149",
        "FINITE MANIFOLD": "#58a6ff",
        "MANIFOLD + DEFECTS": "#3fb950",
    }
    for ucls, col_u in hg_cols.items():
        sub_h = [r for r in hg["catalog"] if r["universe_class"] == ucls and r["d_eff"] > 0]
        if sub_h:
            ax4.scatter(
                [r["d_eff"] for r in sub_h],
                [r.get("defect_gini", 0.0) for r in sub_h],
                c=col_u,
                s=44 if "MANIFOLD" in ucls else 26,
                alpha=0.88,
                edgecolors="#0d1117",
                lw=0.5,
                label=f"{ucls} ({hg['class_counts'].get(ucls, 0)})",
            )
    ax4.axvspan(1.30, 3.10, color="#3fb950", alpha=0.07)
    # Annotate key canonical Wolfram hypergraph universes cleanly
    hg_annot = {
        "Wolfram_2D_Sheet": ("2D Sheet", (8, -12)),
        "Wolfram_Mesh_2D_B": ("2D Mesh B", (8, -10)),
        "Wolfram_Ribbon": ("Ribbon", (8, -2)),
        "Wolfram_Tree_Exp": ("Exp Tree", (-54, 8)),
    }
    for r_h in hg["catalog"]:
        if r_h["name"] in hg_annot and r_h["d_eff"] > 0:
            lbl_a, off_a = hg_annot[r_h["name"]]
            ax4.annotate(
                lbl_a,
                (r_h["d_eff"], r_h.get("defect_gini", 0.0)),
                xytext=off_a,
                textcoords="offset points",
                color=txt_c,
                fontsize=7.3,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=sub_c, lw=0.7),
            )
    ax4.set_title("P2.2: 48 Wolfram Hypergraph Universe Screener", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax4.set_xlabel("Emergent Combinatorial Hausdorff Dimension d_eff", color=sub_c, fontsize=9)
    ax4.set_ylabel("Topological Curvature-Defect Gini", color=sub_c, fontsize=9)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="lower right", fontsize=7.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 & 6 (Bottom-Mid + Bottom-Right): P2.3 12x12 Zero-Shot Empirical RG Transfer Matrix! ---
    ax5 = fig.add_subplot(gs[1, 1:])
    ax5.set_facecolor(panel_c)
    mat_rg = np.array(rg["transfer_matrix_r2"])
    im5 = ax5.imshow(mat_rg, vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest", aspect="auto")
    cb5 = fig.colorbar(im5, ax=ax5, fraction=0.025, pad=0.02)
    cb5.ax.tick_params(colors=sub_c, labelsize=8)
    cb5.set_label("Zero-Shot Cross-Universe Macro R² (B=8, H=8)", color=sub_c, fontsize=8.5)
    # Draw crisp block boxes around the 4 universality classes (3x3 diagonal blocks!)
    for b_i in range(4):
        rect = plt.Rectangle((b_i * 3 - 0.5, b_i * 3 - 0.5), 3, 3, fill=False, edgecolor="#3fb950" if b_i < 3 else "#f85149", lw=2.0)
        ax5.add_patch(rect)
    for i in range(12):
        for j in range(12):
            v = mat_rg[i, j]
            if v > 0.05:
                ax5.text(j, i, f"{v:.2f}", ha="center", va="center", color="#0d1117" if v > 0.65 else txt_c, fontsize=7.0, fontweight="bold")
    ulbls = rg["universe_labels"]
    ax5.set_xticks(range(12))
    ax5.set_xticklabels(ulbls, rotation=32, ha="right", color=sub_c, fontsize=7.8)
    ax5.set_yticks(range(12))
    ax5.set_yticklabels(ulbls, color=sub_c, fontsize=7.8)
    ax5.set_title(
        f"P2.3: Empirical Renormalization Group — 12×12 All-Pairs Zero-Shot Macro-Law Transfer Matrix (B=8, H=8)\n"
        f"Within-Class Ordered R² = {rg['mean_within_class_zeroshot_r2']:.3f} vs. Between = {rg['mean_between_class_zeroshot_r2']:.3f} "
        f"(All-4: {rg['mean_within_class_all4_r2']:.3f} vs {rg['mean_between_class_all4_r2']:.3f} | "
        f"R184→TASEP: {rg['burgers_cross_r2']['R184->TASEP088']:.2f} | R232→Ising5: {rg['ising_cross_r2']['R232->IsingMaj5']:.2f} | R240→Advect: {rg['advection_cross_r2']['R240->Advect1.5%']:.2f})",
        color=txt_c,
        fontsize=9.8,
        fontweight="bold",
        pad=8,
    )
    for sp in ax5.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "53_physics_p21_p23_level2_screening.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved Level 2 (P2.1-P2.3) dashboard -> {fig_path}")
    print(f"Saved Level 2 (P2.1-P2.3) summary   -> {summary_path}")


if __name__ == "__main__":
    main()
