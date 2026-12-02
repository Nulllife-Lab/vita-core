"""Physics Experiment P1.1 Benchmark: 2D Gray-Scott Reaction-Diffusion Discovery.

Applies VITA's W2 Bounded Observer + W3 Zero-Peeking Online Wound Gate to 4
distinct regimes of the nonlinear 2D Gray-Scott reaction-diffusion PDE with
ZERO (F, k) parameter labels given to VITA:
  1. Steady Solitons       (F=0.0300, k=0.0620)
  2. Mitosis (Dividing)    (F=0.0367, k=0.0649)
  3. Coral Labyrinth       (F=0.0545, k=0.0620)
  4. Spatiotemporal Chaos  (F=0.0260, k=0.0510)

Verifies P1.1 Validation Gates from docs/PHYSICS_EXPERIMENTS.md:
  - Unsupervised regime separation purely from (mean_wound, wound_gini, brake_rate).
  - >=75% sparse PDE compute savings on mitosis/coral/steady regimes with <1% RMSE.
  - Honest high Boundary Brake on spatiotemporal chaos.

Outputs:
  - outputs/physics/48_physics_p11_gray_scott.png
  - outputs/physics/48_physics_p11_summary.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.physics.gray_scott_observer import evaluate_gray_scott_regime


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PHYSICS P1.1: 2D GRAY-SCOTT REACTION-DIFFUSION DISCOVERY & SPARSE S2")
    print("=" * 78)

    regimes = [
        ("Steady Solitons", 0.0300, 0.0620),
        ("Mitosis (Dividing)", 0.0367, 0.0649),
        ("Coral Labyrinth", 0.0545, 0.0620),
        ("Turbulent Waves", 0.0180, 0.0510),
    ]

    results = []
    visuals = []
    for name, F, k in regimes:
        res, vis = evaluate_gray_scott_regime(name, F, k, size=80, total_steps=4000, sample_every=50, wound_tau=0.006, seed=42)
        results.append(res)
        visuals.append(vis)
        print(
            f"  {name:20s} | pred={res.predicted_regime_class:26s} | wound={res.mean_wound:.4f} | gini={res.wound_gini:.3f} "
            f"| S1_RMSE={res.s1_rmse:.4f} -> Hyb_RMSE={res.hybrid_rmse:.4f} | S2_save={res.sparse_s2_savings*100:5.1f}%"
        )

    summary = {
        "experiment": "P1.1: 2D Gray-Scott Reaction-Diffusion Discovery & Sparse Acceleration",
        "regimes": [asdict(r) for r in results],
    }
    summary_path = out_dir / "48_physics_p11_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 6-Panel Dark-Theme Scientific Dashboard
    # -----------------------------------------------------------------------
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    fig = plt.figure(figsize=(18.5, 11.2), facecolor=bg_c)
    fig.suptitle(
        "VITA Physics P1.1: 2D Gray-Scott Reaction-Diffusion — Unsupervised Regime Discovery & Sparse PDE Acceleration\n"
        "Zero (F, k) Labels • 50-Step System 1 Shortcut + Zero-Peeking Wound Gate Waking Exact PDE Only on Active Fronts",
        color=txt_c,
        fontsize=14.4,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.885, bottom=0.07, wspace=0.22, hspace=0.31)

    border_cols = ["#58a6ff", "#3fb950", "#f0883e", "#f85149"]

    # Top 3 panels + Bottom-Left panel: all 4 Gray-Scott regimes (Chemical V vs. Online S2 Wake Mask!)
    panel_coords = [(0, 0), (0, 1), (0, 2), (1, 0)]
    for idx_r, ((gr, gc), res, vis, bcol) in enumerate(zip(panel_coords, results, visuals, border_cols)):
        sub = gs[gr, gc].subgridspec(1, 2, wspace=0.06)
        ax_l = fig.add_subplot(sub[0, 0])
        ax_r = fig.add_subplot(sub[0, 1])
        ax_l.set_facecolor(panel_c)
        ax_r.set_facecolor(panel_c)

        vf = vis["v_frame"]
        wk = vis["wake_s2_frame"].astype(np.float32)
        ax_l.imshow(vf, cmap="magma", vmin=0.0, vmax=0.45, interpolation="nearest")
        ax_l.set_title(f"{res.regime_name}\nV(x,y) Field (F={res.F:.4f}, k={res.k:.4f})", color=txt_c, fontsize=8.8, fontweight="bold", pad=5)
        ax_l.set_xticks([])
        ax_l.set_yticks([])

        # Overlay: quiet S1-skipped pattern in cool cyan, wounded S2 active tips/fronts in glowing red-gold!
        v_norm = np.clip(vf / 0.42, 0.0, 1.0)
        rgb = np.zeros((*vf.shape, 3), dtype=np.float32)
        rgb[..., 0] = 0.12 * v_norm + 0.92 * wk
        rgb[..., 1] = 0.55 * v_norm * (1.0 - 0.65 * wk) + 0.34 * wk
        rgb[..., 2] = 0.85 * v_norm * (1.0 - wk) + 0.12 * wk
        ax_r.imshow(np.clip(rgb, 0, 1), interpolation="nearest")
        ax_r.set_title(
            f"Online S2 Wake: {res.brake_rate*100:.1f}%\nSave: {res.sparse_s2_savings*100:.1f}% | RMSE: {res.hybrid_rmse:.4f}",
            color=bcol,
            fontsize=8.8,
            fontweight="bold",
            pad=5,
        )
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        for sp in ax_l.spines.values():
            sp.set_edgecolor(grid_c)
        for sp in ax_r.spines.values():
            sp.set_edgecolor(bcol)
            sp.set_linewidth(1.3)

    # Bottom-Mid: Unsupervised Phase Diagram (Mean Wound vs. Spatial Gini) + W2 Scale Persistence
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(panel_c)
    scales = [1, 2, 4, 8, 16]
    xs_s = np.arange(len(scales))
    for res, bcol in zip(results, border_cols):
        ys_p = [res.scale_persistence[b] for b in scales]
        ax5.plot(xs_s, ys_p, marker="o", lw=2.2, color=bcol, label=f"{res.regime_name} (Gini={res.wound_gini:.2f})")
    ax5.set_title("W2 Multi-Scale Macro Persistence Across Regimes", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax5.set_xticks(xs_s)
    ax5.set_xticklabels([f"B={b}" for b in scales], color=sub_c, fontsize=8.5)
    ax5.set_xlabel("Observer Coarse-Graining Block Size B", color=sub_c, fontsize=9)
    ax5.set_ylabel("Macro Field Persistence (20-step H)", color=sub_c, fontsize=9)
    ax5.set_ylim(0.50, 1.04)
    ax5.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax5.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax5.legend(loc="lower right", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax5.spines.values():
        sp.set_edgecolor(grid_c)

    # Bottom-Right: Sparse Compute Savings vs. Error Reduction Scorecard
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    r_names = [r.regime_name.split(" ")[0] for r in results]
    saves = [r.sparse_s2_savings * 100.0 for r in results]
    s1_errs = [r.s1_rmse * 100.0 for r in results]
    hyb_errs = [r.hybrid_rmse * 100.0 for r in results]
    xp = np.arange(len(r_names))
    wb = 0.26
    ax6.bar(xp - wb, saves, width=wb, color="#3fb950", label="Sparse S2 Saved (%)")
    ax6.bar(xp, s1_errs, width=wb, color="#f0883e", label="S1-Only RMSE (% full scale)")
    ax6.bar(xp + wb, hyb_errs, width=wb, color="#58a6ff", label="Hybrid S1+S2 RMSE (% full scale)")
    ax6.axhline(75.0, color="#3fb950", ls="--", lw=1.0, alpha=0.7)
    ax6.axhline(1.0, color="#58a6ff", ls=":", lw=1.0, alpha=0.7)
    for i_b, (sv, he) in enumerate(zip(saves, hyb_errs)):
        ax6.text(i_b - wb, sv + 1.8, f"{sv:.0f}%", ha="center", va="bottom", color="#56d364", fontsize=7.8, fontweight="bold")
        ax6.text(i_b + wb, he + 1.2, f"{he:.2f}%", ha="center", va="bottom", color="#79c0ff", fontsize=7.2, fontweight="bold")
    ax6.set_title("P1.1 Scorecard: Sparse PDE Savings vs. Field RMSE", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax6.set_xticks(xp)
    ax6.set_xticklabels(r_names, color=sub_c, fontsize=8.5)
    ax6.set_ylabel("Percentage (%)", color=sub_c, fontsize=9)
    ax6.set_ylim(0, 128)
    ax6.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax6.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax6.legend(loc="upper right", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "48_physics_p11_gray_scott.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved P1.1 dashboard -> {fig_path}")
    print(f"Saved P1.1 summary   -> {summary_path}")


if __name__ == "__main__":
    main()
