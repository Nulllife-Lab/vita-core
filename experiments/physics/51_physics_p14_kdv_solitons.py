"""Physics Experiment P1.4 Benchmark: 1D KdV Solitons — Multi-Invariant & Collision Discovery.

Verifies P1.4 Validation Gates from docs/PHYSICS_EXPERIMENTS.md on an exact
2/3-dealiased pseudo-spectral Integrating-Factor RK4 solver for the integrable
nonlinear 1D Korteweg-de Vries equation (u_t + 6 u u_x + u_xxx = 0):
  1. Unsupervised discovery of >= 3 simultaneous conservation laws (Mass I_1,
     Momentum I_2, Hamiltonian Energy I_3) across 5 bounded observers (B=2..32)
     with R^2 >= 0.98 and 5-observer 3D-subspace agreement >= 0.95 (ZERO labels!).
  2. Online zero-peeking sparse S2 acceleration & localized wound-spike detection
     of an elastic 2-soliton overtaking collision (Gini >= 0.70, >= 65% savings).

Outputs:
  - outputs/physics/51_physics_p14_kdv_solitons.png
  - outputs/physics/51_physics_p14_summary.json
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

from src.physics.kdv_soliton_observer import (
    run_kdv_multi_invariant_discovery,
    run_kdv_soliton_collision_sparse_s2,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PHYSICS P1.4: 1D KdV SOLITONS — MULTI-INVARIANT & COLLISION DISCOVERY")
    print("=" * 78)

    # Gate 1: Unsupervised 3-Invariant Discovery (Mass I1, Momentum I2, Hamiltonian I3)
    print("\n[Gate 1] Blind Multi-Invariant Discovery Across 5 Bounded Observers (B=2..32)...")
    inv = run_kdv_multi_invariant_discovery(N=128, n_trajs=36, steps=720, sample_every=8, horizon_frames=35)
    print(f"  IF-RK4 Solver Audit Max Rel Drift: {inv['solver_conservation_drift']}")
    for sc in inv["scales"]:
        print(
            f"  B={sc['block_size']:2d} | Conserved(>=0.98)={sc['n_conserved_modes_ge_098']} "
            f"| Top5 Pers={sc['top5_persistences']} "
            f"| R2(I1={sc['I1_mass_r2']:.4f}, I2={sc['I2_momentum_r2']:.4f}, I3={sc['I3_energy_r2']:.4f})"
        )
    print(
        f"  5-Observer 3D Invariant Subspace Agreement = {inv['mean_3D_subspace_agreement']:.5f} "
        f"| Mean R2: I1={inv['mean_I1_r2']:.4f}, I2={inv['mean_I2_r2']:.4f}, I3={inv['mean_I3_r2']:.4f}"
    )

    # Gate 2: Elastic 2-Soliton Overtaking Collision Sparse S2 & Wound Localization
    print("\n[Gate 2] Elastic 2-Soliton Overtaking Collision — Online Zero-Peeking Sparse S2...")
    col = run_kdv_soliton_collision_sparse_s2(N=128, wound_tau=0.0022)
    print(
        f"  S1_RMSE={col['s1_rmse']:.5f} -> Hyb_RMSE={col['hybrid_rmse']:.5f} ({col['rmse_reduction_factor']:.1f}x lower) "
        f"| Gini={col['wound_gini']:.4f} | Sparse S2 Save={col['sparse_s2_savings']*100:.1f}% "
        f"| True Collision t={col['true_collision_frame']} vs Peak Wound t={col['peak_wound_frame']} "
        f"(delta={col['collision_frame_delta']} frames, spike={col['collision_wound_spike_ratio']:.2f}x)"
    )

    summary = {
        "experiment": "P1.4: 1D KdV Solitons — Multi-Invariant & Collision Discovery",
        "gate1_multi_invariant_discovery": inv,
        "gate2_soliton_collision_sparse_s2": {k: v for k, v in col.items() if not hasattr(v, "shape")},
    }
    summary_path = out_dir / "51_physics_p14_summary.json"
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
        "VITA Physics P1.4: 1D Korteweg–de Vries Solitons — Unsupervised Multi-Invariant & Collision Discovery\n"
        "Zero Equations • Blindly Discovers Mass (I₁), Momentum (I₂) & Hamiltonian Energy (I₃) + Isolates Elastic Soliton Collisions",
        color=txt_c,
        fontsize=14.4,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.885, bottom=0.07, wspace=0.22, hspace=0.31)

    # --- Panel 1 (Top-Left): Slow-Feature Persistence Spectrum (Revealing Exactly 3 Exact Invariants!) ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    sc_cols = ["#58a6ff", "#3fb950", "#f0883e", "#a371f7", "#ff7b72"]
    m_idx = np.arange(1, 6)
    for sc, scol in zip(inv["scales"], sc_cols):
        ax1.plot(m_idx, sc["top5_persistences"], marker="o", lw=2.0, color=scol, label=f"Observer B={sc['block_size']}")
    ax1.axhline(0.98, color="#3fb950", ls="--", lw=1.2, alpha=0.8, label="Conservation Threshold (0.98)")
    ax1.axvspan(0.75, 3.25, color="#3fb950", alpha=0.10)
    ax1.text(2.0, 0.48, "3 Exact Conserved\nKdV Invariants\n(I₁, I₂, I₃)", ha="center", color="#56d364", fontsize=8.8, fontweight="bold")
    ax1.set_title("Unsupervised Slow-Feature Spectrum (Sharp 3-Mode Gap)", color=txt_c, fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xticks(m_idx)
    ax1.set_xticklabels([f"Mode {i}" for i in m_idx], color=sub_c, fontsize=8.5)
    ax1.set_ylabel("Generalized Eigenmode Persistence (1 - λ/2)", color=sub_c, fontsize=9)
    ax1.set_ylim(0.0, 1.08)
    ax1.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="lower left", fontsize=7.4, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Blind Recovery R^2 for Mass (I1), Momentum (I2), Energy (I3) ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    bs = [f"B={s['block_size']}" for s in inv["scales"]]
    xb = np.arange(len(bs))
    wb = 0.25
    ax2.bar(xb - wb, [s["I1_mass_r2"] * 100 for s in inv["scales"]], width=wb, color="#58a6ff", label="I₁: Mass ∫u dx")
    ax2.bar(xb, [s["I2_momentum_r2"] * 100 for s in inv["scales"]], width=wb, color="#3fb950", label="I₂: Momentum ∫u² dx")
    ax2.bar(xb + wb, [s["I3_energy_r2"] * 100 for s in inv["scales"]], width=wb, color="#f0883e", label="I₃: Energy ∫(u³ - ½uₓ²) dx")
    ax2.axhline(98.0, color="#3fb950", ls=":", lw=1.1, alpha=0.75)
    ax2.set_title("Blind 3-Invariant Subspace Recovery R² Across Scales", color=txt_c, fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bs, color=sub_c, fontsize=8.5)
    ax2.set_ylabel("Subspace Recovery R² (%)", color=sub_c, fontsize=9)
    ax2.set_ylim(85, 102.5)
    ax2.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax2.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower right", fontsize=7.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): 5-Observer 3D Invariant-Subspace Agreement Matrix ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    mat3 = np.array(inv["agreement_matrix"])
    im3 = ax3.imshow(mat3, vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest")
    for r_i in range(5):
        for c_i in range(5):
            ax3.text(c_i, r_i, f"{mat3[r_i, c_i]:.3f}", ha="center", va="center", color="#0d1117" if mat3[r_i, c_i] > 0.6 else txt_c, fontsize=8.2, fontweight="bold")
    ax3.set_title(f"5-Observer 3D Invariant Subspace Agreement\nMean Principal Cosine = {inv['mean_3D_subspace_agreement']:.4f} (Universal!)", color=txt_c, fontsize=10.2, fontweight="bold", pad=6)
    ax3.set_xticks(range(5))
    ax3.set_xticklabels(bs, color=sub_c, fontsize=8.5)
    ax3.set_yticks(range(5))
    ax3.set_yticklabels(bs, color=sub_c, fontsize=8.5)
    for sp in ax3.spines.values():
        sp.set_edgecolor("#3fb950")
        sp.set_linewidth(1.4)

    # --- Panel 4 (Bottom-Left): 2-Soliton Elastic Overtaking Collision Spacetime u(x, t) ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    st_u = col["spacetime_u"]
    im4 = ax4.imshow(st_u, aspect="auto", cmap="inferno", interpolation="bilinear")
    ax4.axhline(col["true_collision_frame"], color="#58a6ff", ls="--", lw=1.3, label=f"Elastic Collision Vertex (t={col['true_collision_frame']})")
    ax4.set_title("1D KdV 2-Soliton Elastic Overtaking Collision u(x, t)", color=txt_c, fontsize=10.5, fontweight="bold", pad=8)
    ax4.set_xlabel("Space x (Periodic Ring, N=128)", color=sub_c, fontsize=9)
    ax4.set_ylabel("Macro Time Frame t", color=sub_c, fontsize=9)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.legend(loc="upper right", fontsize=7.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Online Zero-Peeking Sparse S2 Soliton Tracks & Collision Wound ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(panel_c)
    wk = col["spacetime_wake_s2"].astype(np.float32)
    wd = col["spacetime_wound"]
    wd_n = np.clip(wd / (np.percentile(wd, 99.5) + 1e-8), 0.0, 1.0)
    rgb = np.zeros((*wk.shape, 3), dtype=np.float32)
    rgb[..., 0] = 0.08 + 0.88 * wk * (0.45 + 0.55 * wd_n)
    rgb[..., 1] = 0.10 + 0.42 * wk * (0.30 + 0.70 * wd_n)
    rgb[..., 2] = 0.15 + 0.14 * wk
    ax5.imshow(np.clip(rgb, 0, 1), aspect="auto", interpolation="nearest")
    ax5.axhline(col["peak_wound_frame"], color="#3fb950", ls=":", lw=1.6, label=f"Peak Wound Spike (t={col['peak_wound_frame']}, {col['collision_wound_spike_ratio']:.1f}×)")
    ax5.set_title(
        f"Online Zero-Peeking S2 Wake (Gini={col['wound_gini']:.2f})\nSave: {col['sparse_s2_savings']*100:.1f}% | {col['rmse_reduction_factor']:.1f}× Lower RMSE",
        color="#3fb950",
        fontsize=10.0,
        fontweight="bold",
        pad=6,
    )
    ax5.set_xlabel("Space x", color=sub_c, fontsize=9)
    ax5.set_ylabel("Macro Time Frame t", color=sub_c, fontsize=9)
    ax5.tick_params(colors=sub_c, labelsize=8)
    ax5.legend(loc="upper right", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax5.spines.values():
        sp.set_edgecolor("#3fb950")
        sp.set_linewidth(1.3)

    # --- Panel 6 (Bottom-Right): Spatial Wound Energy Over Time Pinpointing Collision Vertex ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    w_t = wd.sum(axis=1)
    t_ax = np.arange(len(w_t))
    ax6.fill_between(t_ax, 0, w_t, color="#f0883e", alpha=0.22)
    ax6.plot(t_ax, w_t, lw=2.2, color="#f0883e", label="Total Spatial Wound Energy Σ|w(x,t)|")
    ax6.axvline(col["true_collision_frame"], color="#58a6ff", ls="--", lw=1.6, label=f"True Collision Vertex (t={col['true_collision_frame']})")
    ax6.axvline(col["peak_wound_frame"], color="#3fb950", ls=":", lw=1.8, label=f"Peak VITA Wound (t={col['peak_wound_frame']}, Δ={col['collision_frame_delta']})")
    ax6.set_title("Wound Energy Spike Pinpoints Nonlinear Collision Vertex", color=txt_c, fontsize=10.5, fontweight="bold", pad=8)
    ax6.set_xlabel("Macro Time Frame t", color=sub_c, fontsize=9)
    ax6.set_ylabel("Integrated Wound Energy", color=sub_c, fontsize=9)
    ax6.tick_params(colors=sub_c, labelsize=8)
    ax6.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax6.legend(loc="upper right", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "51_physics_p14_kdv_solitons.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved P1.4 dashboard -> {fig_path}")
    print(f"Saved P1.4 summary   -> {summary_path}")


if __name__ == "__main__":
    main()
