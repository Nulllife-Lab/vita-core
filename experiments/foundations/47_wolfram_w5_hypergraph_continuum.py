"""Wolfram Problem W5 Benchmark: Metric-Free Causal Invariance & Continuum Limits.

Verifies strictly metric-free, clock-free, asynchronous contractive consensus
on purely combinatorial Wolfram hypergraphs & irregular graphs (ZERO coordinates,
ZERO edge displacement vectors dp_ij):

  - Pillar 5A (Wolfram Hypergraph Rewriting & Emergent Manifold Dimension):
      Evolves 4 canonical discrete topologies (H1 1D Filament, H2 Wolfram 2D Sheet,
      H3 3D Volumetric Complex, H4 Hyperbolic Tree) and measures combinatorial
      Hausdorff ball dimension d_eff(r) purely from BFS graph hops.
  - Pillar 5B (8-Schedule Asynchronous Causal-Order Invariance):
      Tests synchronous, async (0.5, 0.25), single-node random sequential,
      forward, and adversarial reverse sweeps — verifying Banach contraction
      (rho < 1) and exact update-order invariance (max_diff < 1e-3).
  - Pillar 5C (Exact Continuum Laplace PDE Limit & Metric-Free Self-Healing):
      1. Scales coordinate-free Delaunay graphs N = 64 -> 1,024 and measures
         L2 convergence to analytic continuum Laplace PDE nabla^2 u = 0.
      2. Closes W1 Pillar 1B's gap: compiles a 4-state organism DNA onto an
         intrinsic harmonic chart (ZERO dp_ij!), wipes 75% of interior nodes,
         and verifies autonomous metric-free regeneration!

Outputs:
  - outputs/foundations/47_wolfram_w5_hypergraph_continuum.png
  - outputs/foundations/47_wolfram_w5_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.foundations.wolfram_hypergraph_continuum import (
    evolve_wolfram_h1_filament,
    evolve_wolfram_h2_sheet,
    evolve_wolfram_h3_volume,
    evolve_wolfram_h4_hyperbolic_tree,
    make_combinatorial_delaunay_square,
    measure_emergent_dimension,
    verify_causal_order_invariance,
    verify_continuum_laplace_limit,
    verify_metric_free_morphogenesis_healing,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "foundations"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("WOLFRAM PROBLEM W5: METRIC-FREE CAUSAL INVARIANCE & CONTINUUM LIMITS")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # Pillar 5A: Wolfram Hypergraph Rewriting & Emergent Manifold Dimension
    # -----------------------------------------------------------------------
    print("\n[Pillar 5A] Evolving Wolfram Hypergraphs & Measuring Emergent Dimension d_eff(r)...")
    h1 = evolve_wolfram_h1_filament(steps=8)          # 257 nodes (1D chain)
    h2 = evolve_wolfram_h2_sheet(steps=5)             # 545 nodes (2D Wolfram curved sheet)
    h3 = evolve_wolfram_h3_volume(side=10)            # 1000 nodes (3D periodic volumetric complex)
    h4 = evolve_wolfram_h4_hyperbolic_tree(depth=7)   # 382 nodes (hyperbolic tree)

    dim_results = []
    for g in [h1, h2, h3, h4]:
        dr = measure_emergent_dimension(g, max_r=6, n_origins=24, seed=7)
        dim_results.append(dr)
        print(f"  {dr['name']:32s} | N={dr['n_nodes']:4d} E={dr['n_edges']:4d} | d_eff={dr['estimated_dimension']:.3f} | curve={dr['d_eff_curve']}")

    # -----------------------------------------------------------------------
    # Pillar 5B: 8-Schedule Asynchronous Causal-Order Invariance
    # -----------------------------------------------------------------------
    print("\n[Pillar 5B] Verifying 8-Schedule Asynchronous Causal Invariance (Zero Coordinates)...")
    delaunay_256 = make_combinatorial_delaunay_square(256, seed=42)
    inv_graphs = [h2, h3, h4, delaunay_256]
    inv_results = []
    for g in inv_graphs:
        ir = verify_causal_order_invariance(g, n_anchors=12, steps=900)
        inv_results.append(ir)
        print(
            f"  {ir['name']:32s} | 8-sched max_diff={ir['max_schedule_divergence']:.6f} "
            f"| mean_diff={ir['mean_schedule_divergence']:.6f} | rho={ir['empirical_contraction_rho']:.5f}"
        )

    # -----------------------------------------------------------------------
    # Pillar 5C: Exact Continuum Laplace PDE Limit & Metric-Free Morphogenesis
    # -----------------------------------------------------------------------
    print("\n[Pillar 5C-1] Verifying Metric-Free Continuum Laplace PDE Limit (N = 64 -> 1024)...")
    pde_results = verify_continuum_laplace_limit(node_counts=(64, 144, 256, 576, 1024))
    for pr in pde_results:
        print(
            f"  N={pr['n_nodes']:4d} (E={pr['n_edges']:4d}) | L2_PDE_err={pr['l2_pde_error']:.5f} "
            f"| Linf_err={pr['linf_pde_error']:.5f} | corr={pr['pde_correlation']:.6f}"
        )

    # Fit empirical convergence slope in log-log space
    ns = np.array([p["n_nodes"] for p in pde_results], dtype=np.float64)
    errs = np.array([p["l2_pde_error"] for p in pde_results], dtype=np.float64)
    slope = float(np.polyfit(np.log(ns), np.log(errs), 1)[0])
    print(f"  Empirical Continuum Convergence Rate: L2_err ~ N^({slope:.3f})")

    print("\n[Pillar 5C-2] Verifying Metric-Free Self-Healing Morphogenesis (Zero dp_ij, 75% Wipe)...")
    mf_heal = verify_metric_free_morphogenesis_healing(n_nodes=320, wipe_fraction=0.75, seed=13)
    print(
        f"  Metric-Free Delaunay (N={mf_heal['n_nodes']}) | grown={mf_heal['grown_acc']*100:.1f}% "
        f"| 75%_wiped={mf_heal['damaged_acc']*100:.1f}% -> healed={mf_heal['healed_acc']*100:.1f}%"
    )

    summary = {
        "problem": "Wolfram W5: Metric-Free Asynchronous Causal Invariance & Continuum Limits",
        "pillar_5a_emergent_dimensions": dim_results,
        "pillar_5b_causal_invariance": [
            {k: v for k, v in ir.items() if k not in ("wound_traces", "harmonic_chart", "anchors")}
            for ir in inv_results
        ],
        "pillar_5c_continuum_pde": {
            "convergence_exponent": round(slope, 3),
            "scaling": [{k: v for k, v in p.items() if k not in ("graph", "u_pred", "u_exact")} for p in pde_results],
        },
        "pillar_5c_metric_free_healing": {
            k: v for k, v in mf_heal.items() if k not in ("graph", "grown_cls", "damaged_cls", "healed_cls")
        },
    }
    summary_path = out_dir / "47_wolfram_w5_summary.json"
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
        "VITA × Wolfram W5: Metric-Free Asynchronous Causal Invariance & Continuum Geometry Limits\n"
        "Zero Coordinates • Zero Edge Vectors (Δp_ij) • Emergent Dimension, Banach Causal Invariance & Laplace PDE Limit",
        color=txt_c,
        fontsize=14.6,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.885, bottom=0.07, wspace=0.22, hspace=0.31)

    # --- Panel 1 (Top-Left): Emergent Combinatorial Hausdorff Dimension d_eff(r) ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    d_cols = ["#8b949e", "#3fb950", "#58a6ff", "#f85149"]
    for dr, col_d in zip(dim_results, d_cols):
        ax1.plot(dr["radii"], dr["d_eff_curve"], marker="o", lw=2.2, color=col_d, label=f"{dr['name'].split(':')[0]} (d≈{dr['estimated_dimension']:.2f})")
    for d_ref in (1.0, 2.0, 3.0):
        ax1.axhline(d_ref, color=grid_c, ls=":", lw=1.0)
    ax1.set_title("Emergent Manifold Dimension d_eff(r) (Pure BFS Hops)", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax1.set_xlabel("Combinatorial Graph Ball Radius r", color=sub_c, fontsize=9)
    ax1.set_ylabel("Effective Dimension d_eff(r)", color=sub_c, fontsize=9)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.30, linestyle=":")
    ax1.legend(loc="upper left", fontsize=7.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Banach Contraction & Causal Invariance on Wolfram H2 2D Sheet ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    h2_inv = inv_results[0]
    wt = h2_inv["wound_traces"]
    ax2.semilogy(np.arange(len(wt["sync"])), np.maximum(wt["sync"], 1e-12), lw=2.2, color="#58a6ff", label="Synchronous (fire=1.0)")
    ax2.semilogy(np.arange(len(wt["async_0.5"])), np.maximum(wt["async_0.5"], 1e-12), lw=2.2, color="#3fb950", label="Clock-Free Async (fire=0.5)")
    ax2.semilogy(np.arange(len(wt["seq_random"])), np.maximum(wt["seq_random"], 1e-12), lw=2.2, color="#f0883e", label="Random Single-Node Sequential")
    ax2.set_title(
        f"Wolfram H2 Sheet: Banach Causal Invariance\n8-Schedule Max Diff = {h2_inv['max_schedule_divergence']:.2e} | ρ = {h2_inv['empirical_contraction_rho']:.4f}",
        color=txt_c,
        fontsize=10.2,
        fontweight="bold",
        pad=6,
    )
    ax2.set_xlabel("Strictly Local Metric-Free Consensus Steps", color=sub_c, fontsize=9)
    ax2.set_ylabel("Mean Update Wound ||Δu|| (log scale)", color=sub_c, fontsize=9)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="upper right", fontsize=7.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Continuum Laplace PDE Convergence (Log-Log Scaling) ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    ax3.loglog(ns, errs, marker="o", lw=2.4, color="#3fb950", markersize=7, label="Metric-Free Async Consensus L2 Error")
    fit_line = np.exp(np.polyval(np.polyfit(np.log(ns), np.log(errs), 1), np.log(ns)))
    ax3.loglog(ns, fit_line, ls="--", lw=1.5, color="#58a6ff", label=f"Power-Law Fit ~ N^({slope:.2f})")
    for n_v, e_v in zip(ns, errs):
        ax3.annotate(f"N={int(n_v)}\n{e_v:.4f}", xy=(n_v, e_v), xytext=(0, 9), textcoords="offset points", ha="center", color=txt_c, fontsize=7.5)
    ax3.set_title(f"Continuum Laplace PDE Limit (r = {pde_results[-1]['pde_correlation']:.5f})", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax3.set_xlabel("Combinatorial Graph Nodes N (log scale)", color=sub_c, fontsize=9)
    ax3.set_ylabel("L2 Error vs. Analytic ∇²u = 0 (log scale)", color=sub_c, fontsize=9)
    ax3.set_ylim(errs.min() * 0.55, errs.max() * 1.9)
    ax3.tick_params(colors=sub_c, labelsize=8)
    ax3.grid(True, which="both", color=grid_c, alpha=0.30, linestyle=":")
    ax3.legend(loc="lower left", fontsize=7.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): Visual Continuum Laplace Field Emerged from N=1024 Metric-Free Graph ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    p_big = pde_results[-1]
    pts_b = p_big["graph"].ref_positions
    tri_b = mtri.Triangulation(pts_b[:, 0], pts_b[:, 1])
    tcf = ax4.tricontourf(tri_b, p_big["u_pred"], levels=22, cmap="inferno")
    ax4.triplot(tri_b, color="#ffffff", alpha=0.08, lw=0.35)
    cb = fig.colorbar(tcf, ax=ax4, fraction=0.046, pad=0.03)
    cb.ax.tick_params(colors=sub_c, labelsize=7.5)
    ax4.set_title(
        f"Metric-Free Continuum Field (N={p_big['n_nodes']})\nL2 Err={p_big['l2_pde_error']:.4f} | Zero Coords Given!",
        color=txt_c,
        fontsize=10.2,
        fontweight="bold",
        pad=6,
    )
    ax4.set_aspect("equal")
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_edgecolor("#58a6ff")

    # --- Panel 5 (Bottom-Mid): Metric-Free Self-Healing Morphogenesis (Zero dp_ij, 75% Wipe!) ---
    gs_p5 = gs[1, 1].subgridspec(1, 3, wspace=0.07)
    pal = np.array([[0.18, 0.22, 0.28], [1.0, 0.82, 0.22], [0.22, 0.85, 0.96], [0.75, 0.45, 0.98], [0.32, 0.88, 0.48]])
    mf_pts = mf_heal["graph"].ref_positions
    mf_stages = [
        (mf_heal["grown_cls"], f"Metric-Free\nGrown {mf_heal['grown_acc']*100:.0f}%", grid_c),
        (mf_heal["damaged_cls"], f"75% Interior\nWiped ({mf_heal['damaged_acc']*100:.0f}%)", "#f85149"),
        (mf_heal["healed_cls"], f"Healed (0 Δp)\n{mf_heal['healed_acc']*100:.1f}% Exact", "#3fb950"),
    ]
    for i5, (cls5, tit5, ec5) in enumerate(mf_stages):
        ax5 = fig.add_subplot(gs_p5[0, i5])
        ax5.set_facecolor(panel_c)
        ax5.scatter(mf_pts[:, 0], mf_pts[:, 1], c=pal[cls5], s=14, edgecolors="none")
        ax5.set_title(tit5, color=txt_c, fontsize=8.8, fontweight="bold", pad=4)
        ax5.set_aspect("equal")
        ax5.set_xticks([])
        ax5.set_yticks([])
        for sp in ax5.spines.values():
            sp.set_edgecolor(ec5)
            sp.set_linewidth(1.3 if i5 >= 1 else 0.8)

    # --- Panel 6 (Bottom-Right): 8-Schedule Causal Invariance Scorecard Across Topologies ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    inv_names = [ir["name"].split(":")[0].replace("Metric-Free ", "") for ir in inv_results]
    max_ds = [max(ir["max_schedule_divergence"], 1e-7) for ir in inv_results]
    mean_ds = [max(ir["mean_schedule_divergence"], 1e-7) for ir in inv_results]
    xp = np.arange(len(inv_names))
    wb = 0.34
    ax6.bar(xp - wb / 2, max_ds, width=wb, color="#f0883e", label="Max 8-Schedule Diff")
    ax6.bar(xp + wb / 2, mean_ds, width=wb, color="#3fb950", label="Mean 8-Schedule Diff")
    ax6.set_yscale("log")
    ax6.axhline(1e-3, color="#58a6ff", ls="--", lw=1.2, label="Causal-Invariance Tolerance (1e-3)")
    ax6.set_title("8-Schedule Update-Order Invariance Across Topologies", color=txt_c, fontsize=10.4, fontweight="bold", pad=8)
    ax6.set_xticks(xp)
    ax6.set_xticklabels(inv_names, color=sub_c, fontsize=8.0)
    ax6.set_ylabel("Schedule Divergence (log scale, lower = better)", color=sub_c, fontsize=8.8)
    ax6.set_ylim(1e-7, 1e-1)
    ax6.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax6.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax6.legend(loc="upper right", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "47_wolfram_w5_hypergraph_continuum.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved W5 dashboard -> {fig_path}")
    print(f"Saved W5 summary   -> {summary_path}")


if __name__ == "__main__":
    main()
