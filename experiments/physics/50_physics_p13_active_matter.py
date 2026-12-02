"""Physics Experiment P1.3 Benchmark: Active Matter & Collective Phase Transitions.

Verifies P1.3 Validation Gates from docs/PHYSICS_EXPERIMENTS.md across TWO
canonical collective phase transitions with ZERO order-parameter formulas and
ZERO coupling/noise labels given to VITA:
  1. Coupled Kuramoto Oscillators (N=128, exact theoretical K_c = sqrt(8/pi) ~ 1.596)
  2. 2D Vicsek Self-Propelled Flocking Swarm (N=160, disorder -> coherent flock)

Outputs:
  - outputs/physics/50_physics_p13_active_matter.png
  - outputs/physics/50_physics_p13_summary.json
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

from src.physics.active_matter_observer import (
    run_kuramoto_phase_transition_study,
    run_vicsek_flocking_transition_study,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PHYSICS P1.3: ACTIVE MATTER & COLLECTIVE PHASE TRANSITION DISCOVERY")
    print("=" * 78)

    # 1. Kuramoto Synchronization Transition
    print("\n[System A] Kuramoto Oscillators (N=128) — Blind K_c & Order-Parameter Discovery...")
    kura = run_kuramoto_phase_transition_study()
    print(
        f"  Theoretical K_c = {kura['theoretical_Kc']:.3f} | VITA Blindly Detected K_c = {kura['vita_detected_Kc']:.3f} "
        f"| Global Order-Param |r| = {kura['global_R_recovery_corr']:.4f} | 5-Obs Agree = {kura['global_5obs_agreement']:.4f}"
    )
    for row in kura["per_K"]:
        print(
            f"    K={row['K']:4.2f} | True R={row['true_R']:.3f} | Pers={row['mean_persistence']:.3f} "
            f"| 5-Obs Agree={row['cross_observer_agreement']:.3f} | InvIdx={row['invariance_index']:.3f}"
        )

    # 2. 2D Vicsek Self-Propelled Flocking Swarm
    print("\n[System B] 2D Vicsek Flocking Swarm (N=160) — Blind Flocking Onset & Polarization Discovery...")
    vic = run_vicsek_flocking_transition_study()
    print(
        f"  VITA Blindly Detected eta_c = {vic['vita_detected_eta_c']:.3f} "
        f"| Global Polarization |r| = {vic['global_phi_recovery_corr']:.4f}"
    )
    for row in vic["per_eta"]:
        print(
            f"    eta={row['eta']:4.2f} | True Phi={row['true_phi']:.3f} | Pers={row['mean_persistence']:.3f} "
            f"| 4-Obs Agree={row['cross_observer_agreement']:.3f} | InvIdx={row['invariance_index']:.3f}"
        )

    summary = {
        "experiment": "P1.3: Active Matter & Collective Phase Transition Discovery",
        "kuramoto": kura,
        "vicsek_2d": {k: v for k, v in vic.items() if k not in ("sample_disordered", "sample_flocking")},
    }
    summary_path = out_dir / "50_physics_p13_summary.json"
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
        "VITA Physics P1.3: Unsupervised Active-Matter Phase Transitions & Order-Parameter Discovery\n"
        "Zero Order-Parameter Formulas • Zero Coupling/Noise Labels • Cross-Observer Invariance Pinpoints Critical Points",
        color=txt_c,
        fontsize=14.4,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.885, bottom=0.07, wspace=0.22, hspace=0.31)

    # --- Panel 1 (Top-Left): Kuramoto Phase Transition Curve ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    ks = [d["K"] for d in kura["per_K"]]
    ax1.axvline(kura["theoretical_Kc"], color="#f0883e", ls="--", lw=1.4, label=f"Theory K_c = {kura['theoretical_Kc']:.2f}")
    ax1.axvline(kura["vita_detected_Kc"], color="#3fb950", ls=":", lw=2.0, label=f"VITA Detected K_c = {kura['vita_detected_Kc']:.2f}")
    ax1.plot(ks, [d["true_R"] for d in kura["per_K"]], marker="o", lw=2.3, color="#58a6ff", label="True Kuramoto Order Param R(K)")
    ax1.plot(ks, [d["invariance_index"] for d in kura["per_K"]], marker="s", lw=2.4, color="#3fb950", label="VITA Cross-Observer Invariance Index")
    ax1.set_title("Kuramoto Synchronization Transition (N=128)", color=txt_c, fontsize=10.8, fontweight="bold", pad=8)
    ax1.set_xlabel("Coupling Strength K", color=sub_c, fontsize=9)
    ax1.set_ylabel("Order Parameter / Invariance Index", color=sub_c, fontsize=9)
    ax1.set_ylim(-0.04, 1.08)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="lower right", fontsize=7.5, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Kuramoto 5-Observer Agreement Matrices (Disordered vs. Synchronized) ---
    gs_km = gs[0, 1].subgridspec(1, 2, wspace=0.14)
    sc_k = ["B2", "B4", "B8", "B16", "B32"]
    for i_m, (k_idx, m_tit, ec_m) in enumerate(
        [
            (0, f"Incoherent Gas (K={kura['per_K'][0]['K']:.1f})\nAgree = {kura['per_K'][0]['cross_observer_agreement']:.2f}", "#f85149"),
            (-1, f"Synchronized (K={kura['per_K'][-1]['K']:.1f})\nAgree = {kura['per_K'][-1]['cross_observer_agreement']:.2f}", "#3fb950"),
        ]
    ):
        axm = fig.add_subplot(gs_km[0, i_m])
        axm.set_facecolor(panel_c)
        mat = np.array(kura["per_K"][k_idx]["agreement_matrix"])
        axm.imshow(mat, vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest")
        axm.set_title(m_tit, color=txt_c, fontsize=9.0, fontweight="bold", pad=5)
        axm.set_xticks(range(5))
        axm.set_xticklabels(sc_k, color=sub_c, fontsize=7.5)
        axm.set_yticks(range(5))
        axm.set_yticklabels(sc_k if i_m == 0 else [], color=sub_c, fontsize=7.5)
        for sp in axm.spines.values():
            sp.set_edgecolor(ec_m)
            sp.set_linewidth(1.3)

    # --- Panel 3 (Top-Right): Vicsek 2D Flocking Phase Transition Curve ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    etas = [d["eta"] for d in vic["per_eta"]]
    ax3.axvline(vic["vita_detected_eta_c"], color="#3fb950", ls=":", lw=2.0, label=f"VITA Detected η_c = {vic['vita_detected_eta_c']:.2f}")
    ax3.plot(etas, [d["true_phi"] for d in vic["per_eta"]], marker="o", lw=2.3, color="#58a6ff", label="True Flocking Polarization Φ(η)")
    ax3.plot(etas, [d["invariance_index"] for d in vic["per_eta"]], marker="s", lw=2.4, color="#3fb950", label="VITA Cross-Observer Invariance Index")
    ax3.invert_xaxis()  # High noise (left) -> Low noise / Order (right)
    ax3.set_title("2D Vicsek Flocking Phase Transition (N=160)", color=txt_c, fontsize=10.8, fontweight="bold", pad=8)
    ax3.set_xlabel("Angular Noise η (Disorder → Coherent Flock)", color=sub_c, fontsize=9)
    ax3.set_ylabel("Polarization / Invariance Index", color=sub_c, fontsize=9)
    ax3.set_ylim(-0.04, 1.08)
    ax3.tick_params(colors=sub_c, labelsize=8)
    ax3.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax3.legend(loc="upper left", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 & 5 (Bottom-Left & Bottom-Mid): Vicsek Swarm Quiver Plots (Disordered vs. Flocking) ---
    for col_i, (s_key, p_tit, b_col) in enumerate(
        [
            ("sample_disordered", f"Vicsek Active Gas (η={vic['per_eta'][0]['eta']:.1f})\nΦ = {vic['per_eta'][0]['true_phi']:.2f} | InvIdx = {vic['per_eta'][0]['invariance_index']:.2f}", "#f85149"),
            ("sample_flocking", f"Vicsek Coherent Flock (η={vic['per_eta'][-1]['eta']:.2f})\nΦ = {vic['per_eta'][-1]['true_phi']:.2f} | InvIdx = {vic['per_eta'][-1]['invariance_index']:.2f}", "#3fb950"),
        ]
    ):
        axq = fig.add_subplot(gs[1, col_i])
        axq.set_facecolor(panel_c)
        sm = vic[s_key]
        pos = sm["last_pos"]
        th = sm["last_theta"]
        # Color arrows by heading angle (cyclic hsv -> uniform color when flocked!)
        hue = (th + np.pi) / (2.0 * np.pi)
        cols = plt.cm.hsv(hue)
        axq.quiver(pos[:, 0], pos[:, 1], np.cos(th), np.sin(th), color=cols, scale=22, width=0.006, headwidth=3.8)
        axq.set_title(p_tit, color=txt_c, fontsize=10.2, fontweight="bold", pad=6)
        axq.set_xlim(0, 10)
        axq.set_ylim(0, 10)
        axq.set_aspect("equal")
        axq.set_xticks([])
        axq.set_yticks([])
        for sp in axq.spines.values():
            sp.set_edgecolor(b_col)
            sp.set_linewidth(1.4)

    # --- Panel 6 (Bottom-Right): P1.3 Unsupervised Order-Parameter Discovery Scorecard ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    cats = ["Kuramoto R\n|r| (%)", "Kuramoto\n5-Obs Agree", "Vicsek Φ\n|r| (%)", "Vicsek Flock\n4-Obs Agree"]
    vals = [
        kura["global_R_recovery_corr"] * 100.0,
        kura["global_5obs_agreement"] * 100.0,
        vic["global_phi_recovery_corr"] * 100.0,
        vic["per_eta"][-1]["cross_observer_agreement"] * 100.0,
    ]
    bcols = ["#58a6ff", "#3fb950", "#f0883e", "#a371f7"]
    xp = np.arange(len(cats))
    bars = ax6.bar(xp, vals, width=0.52, color=bcols)
    ax6.axhline(95.0, color="#3fb950", ls="--", lw=1.1, alpha=0.7)
    for b_r, v_s in zip(bars, vals):
        ax6.text(b_r.get_x() + b_r.get_width() / 2.0, v_s + 2.0, f"{v_s:.1f}%", ha="center", va="bottom", color=txt_c, fontsize=8.8, fontweight="bold")
    ax6.set_title("P1.3 Scorecard: Blind Order-Parameter Recovery", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax6.set_xticks(xp)
    ax6.set_xticklabels(cats, color=sub_c, fontsize=8.2)
    ax6.set_ylabel("Score (%)", color=sub_c, fontsize=9)
    ax6.set_ylim(0, 118)
    ax6.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax6.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "50_physics_p13_active_matter.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved P1.3 dashboard -> {fig_path}")
    print(f"Saved P1.3 summary   -> {summary_path}")


if __name__ == "__main__":
    main()
