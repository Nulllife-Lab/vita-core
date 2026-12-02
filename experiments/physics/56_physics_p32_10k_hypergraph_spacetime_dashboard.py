"""
VITA Level 3 Physics (P3.2): 10,000-Universe Wolfram Hypergraph Spacetime Dashboard
===================================================================================
Reads outputs/physics/56_physics_p32_10k_hypergraph_summary.json produced by the
native parallel Rust engine (src/physics/rust_ruliology/src/bin/vita_hypergraph_screener.rs),
computes a genuine 3D spectral Laplacian embedding of the #1 discovered causally-
invariant 3D-spacetime + matter-defect universe, and saves:
  - outputs/physics/56_physics_p32_10k_hypergraph_spacetime.png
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


def spectral_embed_3d(n_nodes: int, edges: list[list[int]]) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Compute normalized Laplacian 3D spectral embedding (v1, v2, v3) and vertex defect magnitudes."""
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    clean_edges = []
    for u, v in edges:
        if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v and adj[u, v] == 0.0:
            adj[u, v] = 1.0
            adj[v, u] = 1.0
            clean_edges.append((u, v))
    deg = adj.sum(axis=1)
    keep = np.where(deg > 0)[0]
    if len(keep) < 6:
        return np.zeros((1, 3)), np.zeros(1), []
    sub_adj = adj[np.ix_(keep, keep)]
    sub_deg = sub_adj.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(sub_deg, 1.0))
    lap = np.eye(len(keep)) - (sub_adj * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    evals, evecs = np.linalg.eigh(lap)
    # First 3 non-trivial Fiedler eigenvectors
    coords = evecs[:, 1:4]
    defects = np.abs(sub_deg - float(np.median(sub_deg)))
    idx_map = {int(old): new for new, old in enumerate(keep)}
    mapped_edges = [(idx_map[u], idx_map[v]) for (u, v) in clean_edges if u in idx_map and v in idx_map]
    return coords, defects, mapped_edges


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    summary_path = out_dir / "56_physics_p32_10k_hypergraph_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing P3.2 JSON summary: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    cc = data["class_counts"]
    print(f"Loaded P3.2 10,000-hypergraph scan ({data['scan_time_s']:.3f} s on {data['n_threads']} threads | {data['universes_per_sec']:,.0f} univ/s)")
    print(f"  3D Spacetime + Defects found: {cc['spacetime_3d_with_defects']:,} / {data['n_rules_screened']:,}")

    # -----------------------------------------------------------------------
    # 6-Panel Dark-Theme Scientific Dashboard
    # -----------------------------------------------------------------------
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    fig = plt.figure(figsize=(18.8, 11.6), facecolor=bg_c)
    fig.suptitle(
        f"VITA Level 3 Physics (P3.2): Parallel Rust 10,000-Universe Wolfram Hypergraph Spacetime Screener\n"
        f"{data['n_rules_screened']:,} Discrete Universes (×2 Causal Schedules) in {data['scan_time_s']:.2f} s ({data['universes_per_sec']:,.0f} univ/s) "
        f"• Isolated {cc['spacetime_3d_with_defects']} Rare 3D Spacetime + Matter-Defect Candidates",
        color=txt_c,
        fontsize=13.6,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.88, bottom=0.065, wspace=0.29, hspace=0.31)

    # --- Panel 1 (Top-Left): Empirical Dimension Distribution P(d_eff) Across 10,000 Universes ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    bins_x = [b["bin_center"] for b in data["dim_histogram"]]
    bins_y = [b["count"] for b in data["dim_histogram"]]
    bar_cols = [
        "#8b949e" if x < 1.35 else "#58a6ff" if x < 2.55 else "#3fb950" if x <= 3.55 else "#f85149"
        for x in bins_x
    ]
    ax1.bar(bins_x, bins_y, width=0.17, color=bar_cols, edgecolor="#0d1117", lw=0.4)
    ax1.axvspan(2.55, 3.55, color="#3fb950", alpha=0.10, label="3D Spacetime Band (2.55–3.55)")
    ax1.axvline(3.0, color="#ffd700", ls="--", lw=1.3, label="d_eff = 3.0 (3D Space)")
    ax1.set_title("Empirical Dimension Distribution P(d_eff) Across 10,000 Rules", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax1.set_xlabel("Emergent Combinatorial Hausdorff Dimension d_eff", color=sub_c, fontsize=8.8)
    ax1.set_ylabel("Number of Hypergraph Universes", color=sub_c, fontsize=8.8)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="upper right", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): 10,000-Universe Spacetime Phase Atlas (d_eff vs Defect Gini) ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    cls_map = [
        ("1D FILAMENT / TREE", "#8b949e", 11, 0.45),
        ("2D MANIFOLD", "#58a6ff", 13, 0.55),
        ("EXPONENTIAL BLOWUP", "#f85149", 13, 0.55),
        ("3D SMOOTH MANIFOLD", "#a371f7", 18, 0.72),
        ("3D SPACETIME + DEFECTS", "#3fb950", 24, 0.90),
    ]
    atlas = data["atlas_sample"]
    for cname, col, sz, alp in cls_map:
        pts = [p for p in atlas if p["universe_class"] == cname]
        if pts:
            ax2.scatter(
                [p["d_eff"] for p in pts],
                [p["defect_gini"] for p in pts],
                c=col,
                s=sz,
                alpha=alp,
                edgecolors="none",
                label=cname,
            )
    if data["top_20_3d_spacetime_defects"]:
        hero = data["top_20_3d_spacetime_defects"][0]
        ax2.scatter([hero["d_eff"]], [hero["defect_gini"]], c="#ffd700", marker="*", s=200, edgecolors="#0d1117", lw=0.7, zorder=9, label=f"#1 {hero['name']}")
    ax2.axvspan(2.55, 3.55, color="#3fb950", alpha=0.07)
    ax2.set_title("10,000-Universe Geometry vs. Curvature-Defect Atlas", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax2.set_xlabel("Emergent Hausdorff Dimension d_eff", color=sub_c, fontsize=8.8)
    ax2.set_ylabel("Topological Curvature-Defect Gini", color=sub_c, fontsize=8.8)
    ax2.set_xlim(0.2, 5.1)
    ax2.set_ylim(-0.04, 1.03)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower right", fontsize=7.0, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Exact 10,000-Universe Discrete Spacetime Taxonomy ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    t_lbls = [
        "2D Manifold",
        "1D Filament / Tree",
        "Degenerate / Dead",
        "3D Spacetime + Defects",
        "3D Smooth / Non-Inv.",
        "Exponential Blowup",
    ]
    t_vals = [
        cc["manifold_2d"],
        cc["filament_1d_tree"],
        cc["degenerate_dead"],
        cc["spacetime_3d_with_defects"],
        cc["spacetime_3d_smooth"],
        cc["exponential_blowup"],
    ]
    t_cols = ["#58a6ff", "#8b949e", "#484f58", "#3fb950", "#a371f7", "#f85149"]
    # Sort descending so chart reads cleanly
    order3 = np.argsort(t_vals)[::-1]
    t_lbls = [t_lbls[i] for i in order3]
    t_vals = [t_vals[i] for i in order3]
    t_cols = [t_cols[i] for i in order3]
    y3 = np.arange(len(t_lbls))
    bars3 = ax3.barh(y3, t_vals, height=0.56, color=t_cols)
    for b, val in zip(bars3, t_vals):
        pct = 100.0 * val / float(data["n_rules_screened"])
        ax3.text(val + max(t_vals) * 0.02, b.get_y() + b.get_height() / 2, f"{val:,} ({pct:.1f}%)", va="center", ha="left", color=txt_c, fontsize=8.0, fontweight="bold")
    ax3.set_title("Exact Taxonomy of ALL 10,000 Hypergraph Universes", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(t_lbls, color=sub_c, fontsize=8.1)
    ax3.set_xlabel("Number of Discrete Spacetime Rules (Sum = 10,000)", color=sub_c, fontsize=8.6)
    ax3.set_xlim(0, max(t_vals) * 1.34)
    ax3.invert_yaxis()
    ax3.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax3.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): Dual-Schedule Causal Invariance vs. Dimension ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    for cname, col, sz, alp in cls_map:
        pts = [p for p in atlas if p["universe_class"] == cname]
        if pts:
            ax4.scatter(
                [p["d_eff"] for p in pts],
                [p["causal_invariance"] for p in pts],
                c=col,
                s=sz,
                alpha=alp,
                edgecolors="none",
            )
    ax4.axhline(0.88, color="#ffd700", ls="--", lw=1.2, label="Causal Invariance Gate (≥ 0.88)")
    ax4.axvspan(2.55, 3.55, color="#3fb950", alpha=0.07)
    ax4.set_title("Dual-Schedule Causal-Order Invariance vs. Dimension", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax4.set_xlabel("Emergent Hausdorff Dimension d_eff", color=sub_c, fontsize=8.8)
    ax4.set_ylabel("Causal-Order Invariance (Schedule A vs B)", color=sub_c, fontsize=8.8)
    ax4.set_xlim(0.2, 5.1)
    ax4.set_ylim(0.35, 1.04)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="lower left", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Live 3D Spectral Embedding of #1 Discovered 3D Spacetime + Defects ---
    ax5 = fig.add_subplot(gs[1, 1], projection="3d")
    ax5.set_facecolor(panel_c)
    hero_g = data.get("hero_3d_manifold")
    if hero_g is not None:
        coords, defects, m_edges = spectral_embed_3d(int(hero_g["n_nodes"]), hero_g["edges"])
        # Draw a crisp subset of manifold edges (up to 900) for clean 3D mesh legibility
        step_e = max(1, len(m_edges) // 900)
        for u, v in m_edges[::step_e]:
            ax5.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                [coords[u, 2], coords[v, 2]],
                color="#3b526b",
                alpha=0.28,
                lw=0.55,
            )
        # Highlight curvature defects in bright gold/orange vs smooth blue manifold vertices
        d_norm = defects / max(1.0, float(defects.max()))
        sc5 = ax5.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            c=d_norm,
            cmap="plasma",
            s=14 + 38 * d_norm,
            alpha=0.92,
            edgecolors="#0d1117",
            lw=0.2,
        )
        ax5.set_title(
            f"#1 Discovered 3D Spacetime + Defects ({hero_g['name']})\n"
            f"d_eff={hero_g['d_eff']:.2f} • Causal Inv={hero_g['causal_invariance']:.3f} • Defect Gini={hero_g['defect_gini']:.2f}",
            color="#ffd700",
            fontsize=9.4,
            fontweight="bold",
            pad=2,
        )
        ax5.set_xticks([])
        ax5.set_yticks([])
        ax5.set_zticks([])
        ax5.xaxis.pane.fill = False
        ax5.yaxis.pane.fill = False
        ax5.zaxis.pane.fill = False
        ax5.xaxis.pane.set_edgecolor(grid_c)
        ax5.yaxis.pane.set_edgecolor(grid_c)
        ax5.zaxis.pane.set_edgecolor(grid_c)
        ax5.view_init(elev=24, azim=42)

    # --- Panel 6 (Bottom-Right): Top-10 Discovered Rare 3D Spacetime + Defect Universes ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    top10 = data["top_20_3d_spacetime_defects"][:10]
    y6 = np.arange(len(top10))
    sc6 = [r["spacetime_3d_score"] for r in top10]
    bars6 = ax6.barh(y6, sc6, height=0.58, color=["#ffd700"] + ["#3fb950"] * (len(top10) - 1))
    vmax6 = max(0.5, max(sc6)) if sc6 else 1.0
    for b, r in zip(bars6, top10):
        ax6.text(
            r["spacetime_3d_score"] + vmax6 * 0.02,
            b.get_y() + b.get_height() / 2,
            f"d={r['d_eff']:.2f} | inv={r['causal_invariance']:.2f} | g={r['defect_gini']:.2f}",
            va="center",
            ha="left",
            color=txt_c,
            fontsize=7.3,
            fontweight="bold",
        )
    ax6.set_title("Top-10 Discovered 3D Spacetime + Defect Universes", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax6.set_yticks(y6)
    ax6.set_yticklabels([f"#{i+1} {r['name']}" for i, r in enumerate(top10)], color=sub_c, fontsize=7.8)
    ax6.set_xlabel("3D Spacetime + Curvature-Defect Composite Score", color=sub_c, fontsize=8.6)
    ax6.set_xlim(0, vmax6 * 1.68)
    ax6.invert_yaxis()
    ax6.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax6.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    out_png = out_dir / "56_physics_p32_10k_hypergraph_spacetime.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P3.2 10,000-hypergraph spacetime dashboard -> {out_png}")


if __name__ == "__main__":
    main()
