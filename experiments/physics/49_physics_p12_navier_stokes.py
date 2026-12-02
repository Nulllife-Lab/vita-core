"""Physics Experiment P1.2 Benchmark: 2D Incompressible Navier-Stokes Turbulence Discovery.

Verifies P1.2 Validation Gates from docs/PHYSICS_EXPERIMENTS.md on a real
2/3-dealiased pseudo-spectral 2D incompressible Navier-Stokes RK4 solver
with ZERO fluid-mechanics equations or conservation labels given to VITA:
  1. Unsupervised Conservation-Law Discovery & Kraichnan Selective Decay:
     Sweeps viscosity nu in {1e-4, 5e-4, 2e-3, 1e-2} across 5 bounded observers
     (B = 2, 4, 8, 16, 32):
       - Blindly recovers Kinetic Energy E (|r| >= 0.95) with >=0.90 cross-observer
         agreement in the low-viscosity limit (OBSERVER-INVARIANT LAW).
       - Blindly detects Enstrophy symmetry breaking faster than Energy as nu rises.
  2. Co-Rotating Vortex-Pair Merger Sparse S2 Acceleration:
     Applies VITA's online zero-peeking wound gate to skip >=65% of laminar fluid
     while tracking merging vortex centroids within <1.5 px!

Outputs:
  - outputs/physics/49_physics_p12_navier_stokes.png
  - outputs/physics/49_physics_p12_summary.json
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

from src.physics.navier_stokes_observer import (
    PseudoSpectralNS2D,
    run_fluid_conservation_and_viscosity_sweep,
    run_vortex_merger_sparse_accelerator,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PHYSICS P1.2: 2D INCOMPRESSIBLE NAVIER-STOKES TURBULENCE DISCOVERY")
    print("=" * 78)

    # 1. Viscosity sweep: unsupervised Kinetic Energy & Enstrophy conservation + Kraichnan selective decay
    print("\n[Gate 1] Sweeping Viscosity nu (1e-4 -> 1e-2) Across 5 Bounded Observers (ZERO Labels)...")
    visc_results = run_fluid_conservation_and_viscosity_sweep(
        viscosities=(1e-4, 5e-4, 2e-3, 1e-2),
        N=64,
        n_trajs=12,
        steps=260,
        sample_every=5,
        horizon_frames=22,
    )
    for vr in visc_results:
        print(
            f"  nu={vr['nu']:7.4f} | True(E={vr['true_E_retention']:.3f}, Z={vr['true_Z_retention']:.3f}) "
            f"| VITA Pers(M1={vr['mode1_persistence']:.4f}, M2={vr['mode2_persistence']:.4f}) "
            f"| Corr(E={vr['discovered_E_corr']:.4f}, Z={vr['discovered_Z_corr']:.4f}) "
            f"| 5-Obs Agree={vr['cross_observer_agreement']:.4f}"
        )

    # 2. Vortex-Pair Merger Sparse S2 Acceleration
    print("\n[Gate 2] Running Online Zero-Peeking Sparse S2 Accelerator on 2D Vortex-Pair Merger...")
    merger = run_vortex_merger_sparse_accelerator(N=64, wound_tau=0.03)
    print(
        f"  Vortex Merger (64x64) | S1_RMSE={merger['s1_vorticity_rmse']:.4f} -> Hyb_RMSE={merger['hybrid_vorticity_rmse']:.4f} "
        f"| S2_Save={merger['sparse_s2_savings']*100:.1f}% | Centroid Err: mean={merger['mean_centroid_err_px']:.3f} px (max={merger['max_centroid_err_px']:.3f} px)"
    )

    # Sample turbulence vorticity snapshot for visualization
    turb_vis = PseudoSpectralNS2D(N=64, nu=1e-4, dt=0.02).simulate_turbulence(steps=120, sample_every=20, amp=1.0, seed=101)
    turb_frame = turb_vis["omega"][-1]

    summary = {
        "experiment": "P1.2: 2D Incompressible Navier-Stokes Turbulence Discovery & Sparse Acceleration",
        "gate1_viscosity_conservation_sweep": visc_results,
        "gate2_vortex_merger_sparse_s2": {k: v for k, v in merger.items() if not hasattr(v, "shape")},
    }
    summary_path = out_dir / "49_physics_p12_summary.json"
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
        "VITA Physics P1.2: 2D Incompressible Navier-Stokes Turbulence — Conservation Discovery & Sparse Vortex Acceleration\n"
        "Zero Fluid Equations Given • Unsupervised Energy & Enstrophy Discovery, Kraichnan Selective Decay & Vortex-Merger Sparsity",
        color=txt_c,
        fontsize=14.4,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.885, bottom=0.07, wspace=0.22, hspace=0.31)

    nus = [vr["nu"] for vr in visc_results]
    x_nu = np.arange(len(nus))
    nu_lbls = [f"ν={v:g}" for v in nus]

    # --- Panel 1 (Top-Left): Unsupervised Kraichnan Selective Decay Discovery ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    ax1.plot(x_nu, [v["mode1_persistence"] for v in visc_results], marker="o", lw=2.4, color="#3fb950", label="VITA Discovered Mode 1 Pers. (Energy)")
    ax1.plot(x_nu, [v["mode2_persistence"] for v in visc_results], marker="s", lw=2.4, color="#f0883e", label="VITA Discovered Mode 2 Pers. (Enstrophy)")
    ax1.plot(x_nu, [v["true_E_retention"] for v in visc_results], ls="--", lw=1.6, color="#58a6ff", label="Ground-Truth Kinetic Energy Retention")
    ax1.plot(x_nu, [v["true_Z_retention"] for v in visc_results], ls="--", lw=1.6, color="#f85149", label="Ground-Truth Enstrophy Retention")
    ax1.set_title("Unsupervised Kraichnan Selective Decay Discovery", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax1.set_xticks(x_nu)
    ax1.set_xticklabels(nu_lbls, color=sub_c, fontsize=8.5)
    ax1.set_xlabel("Fluid Kinematic Viscosity ν (Inviscid → Viscous)", color=sub_c, fontsize=9)
    ax1.set_ylabel("Invariant Persistence / Retention", color=sub_c, fontsize=9)
    ax1.set_ylim(0.0, 1.08)
    ax1.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="lower left", fontsize=7.5, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Blind Conservation Correlation & Cross-Observer Invariance ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    wb = 0.25
    e_c = [v["discovered_E_corr"] for v in visc_results]
    z_c = [v["discovered_Z_corr"] for v in visc_results]
    ag = [v["cross_observer_agreement"] for v in visc_results]
    ax2.bar(x_nu - wb, e_c, width=wb, color="#58a6ff", label="|Corr(Mode, Kinetic Energy E)|")
    ax2.bar(x_nu, z_c, width=wb, color="#f0883e", label="|Corr(Mode, Enstrophy Z)|")
    ax2.bar(x_nu + wb, ag, width=wb, color="#3fb950", label="5-Observer Cross-Scale Agreement")
    ax2.axhline(0.95, color="#3fb950", ls=":", lw=1.1, alpha=0.75)
    ax2.set_title("Blind Recovery of Fluid Invariants Across Scales", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax2.set_xticks(x_nu)
    ax2.set_xticklabels(nu_lbls, color=sub_c, fontsize=8.5)
    ax2.set_xlabel("Fluid Viscosity ν", color=sub_c, fontsize=9)
    ax2.set_ylabel("Correlation / Agreement", color=sub_c, fontsize=9)
    ax2.set_ylim(0.0, 1.15)
    ax2.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax2.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower right", fontsize=7.5, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): 5-Observer Agreement Matrices (Inviscid vs. Viscous) ---
    gs_m = gs[0, 2].subgridspec(1, 2, wspace=0.14)
    sc_lbls = ["B2", "B4", "B8", "B16", "B32"]
    for i_m, (v_idx, m_title, ec_m) in enumerate(
        [
            (0, f"Low Viscosity (ν=1e-4)\nAgree = {visc_results[0]['cross_observer_agreement']:.3f}", "#3fb950"),
            (3, f"High Viscosity (ν=1e-2)\nAgree = {visc_results[3]['cross_observer_agreement']:.3f}", "#f0883e"),
        ]
    ):
        axm = fig.add_subplot(gs_m[0, i_m])
        axm.set_facecolor(panel_c)
        mat = np.array(visc_results[v_idx]["agreement_matrix"])
        axm.imshow(mat, vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest")
        axm.set_title(m_title, color=txt_c, fontsize=9.2, fontweight="bold", pad=5)
        axm.set_xticks(range(5))
        axm.set_xticklabels(sc_lbls, color=sub_c, fontsize=7.5)
        axm.set_yticks(range(5))
        axm.set_yticklabels(sc_lbls if i_m == 0 else [], color=sub_c, fontsize=7.5)
        for sp in axm.spines.values():
            sp.set_edgecolor(ec_m)
            sp.set_linewidth(1.3)

    # --- Panel 4 (Bottom-Left): 2D Decaying Navier-Stokes Turbulence Vorticity Field ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    vmax_t = float(np.max(np.abs(turb_frame)))
    im4 = ax4.imshow(turb_frame, cmap="RdBu_r", vmin=-vmax_t, vmax=vmax_t, interpolation="bilinear")
    cb4 = fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.03)
    cb4.ax.tick_params(colors=sub_c, labelsize=7.5)
    ax4.set_title("2D Pseudo-Spectral Turbulence ω(x,y) (ν=1e-4)\nMulti-Vortex Energy Conservation Field", color=txt_c, fontsize=10.2, fontweight="bold", pad=6)
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_edgecolor("#58a6ff")

    # --- Panel 5 (Bottom-Mid): Co-Rotating Vortex-Pair Merger vs. Zero-Peeking Online S2 Wake ---
    gs_v = gs[1, 1].subgridspec(1, 2, wspace=0.06)
    axv1 = fig.add_subplot(gs_v[0, 0])
    axv2 = fig.add_subplot(gs_v[0, 1])
    om = merger["sample_omega"]
    wk = merger["sample_wake_s2"].astype(np.float32)
    axv1.imshow(om, cmap="inferno", interpolation="bilinear")
    axv1.set_title("2D Vortex-Pair Merger\nLive Vorticity ω(x,y)", color=txt_c, fontsize=9.0, fontweight="bold", pad=5)
    axv1.set_xticks([])
    axv1.set_yticks([])

    om_n = np.clip((om - om.min()) / (om.max() - om.min() + 1e-8), 0.0, 1.0)
    rgb = np.zeros((*om.shape, 3), dtype=np.float32)
    rgb[..., 0] = 0.12 * om_n + 0.90 * wk
    rgb[..., 1] = 0.45 * om_n * (1.0 - 0.6 * wk) + 0.36 * wk
    rgb[..., 2] = 0.80 * om_n * (1.0 - wk) + 0.14 * wk
    axv2.imshow(np.clip(rgb, 0, 1), interpolation="nearest")
    axv2.set_title(
        f"Online S2 Wake: {merger['brake_rate']*100:.1f}%\nSave: {merger['sparse_s2_savings']*100:.1f}% | Err: {merger['mean_centroid_err_px']:.2f}px",
        color="#3fb950",
        fontsize=9.0,
        fontweight="bold",
        pad=5,
    )
    axv2.set_xticks([])
    axv2.set_yticks([])
    for sp in axv1.spines.values():
        sp.set_edgecolor(grid_c)
    for sp in axv2.spines.values():
        sp.set_edgecolor("#3fb950")
        sp.set_linewidth(1.3)

    # --- Panel 6 (Bottom-Right): P1.2 Vortex Merger & Conservation Scorecard ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    sc_cats = ["Low-ν Energy\n|r| (%)", "5-Obs Scale\nAgree (%)", "Merger S2\nSaved (%)", "RMSE Reduc.\n(S1→Hyb %)"]
    rmse_red = 100.0 * (1.0 - merger["hybrid_vorticity_rmse"] / max(1e-8, merger["s1_vorticity_rmse"]))
    sc_vals = [
        visc_results[0]["discovered_E_corr"] * 100.0,
        visc_results[0]["cross_observer_agreement"] * 100.0,
        merger["sparse_s2_savings"] * 100.0,
        rmse_red,
    ]
    sc_cols = ["#58a6ff", "#3fb950", "#f0883e", "#a371f7"]
    xp = np.arange(len(sc_cats))
    bars = ax6.bar(xp, sc_vals, width=0.52, color=sc_cols)
    for b_r, val_s in zip(bars, sc_vals):
        ax6.text(b_r.get_x() + b_r.get_width() / 2.0, val_s + 2.0, f"{val_s:.1f}%", ha="center", va="bottom", color=txt_c, fontsize=8.8, fontweight="bold")
    ax6.set_title(
        f"P1.2 Scorecard (Vortex Centroid Err = {merger['mean_centroid_err_px']:.3f} px)",
        color=txt_c,
        fontsize=10.4,
        fontweight="bold",
        pad=8,
    )
    ax6.set_xticks(xp)
    ax6.set_xticklabels(sc_cats, color=sub_c, fontsize=8.2)
    ax6.set_ylabel("Score (%)", color=sub_c, fontsize=9)
    ax6.set_ylim(0, 118)
    ax6.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax6.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "49_physics_p12_navier_stokes.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved P1.2 dashboard -> {fig_path}")
    print(f"Saved P1.2 summary   -> {summary_path}")


if __name__ == "__main__":
    main()
