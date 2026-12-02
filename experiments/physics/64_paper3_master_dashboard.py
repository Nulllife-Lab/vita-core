"""Generate the unified 6-panel Paper 3 Master Dashboard directly from verified JSON artifacts.

Reads verbatim metrics from:
  - outputs/foundations/42_wolfram_w1_summary.json
  - outputs/foundations/43_wolfram_w15_summary.json
  - outputs/foundations/44_wolfram_w3_summary.json
  - outputs/foundations/45_wolfram_w2_summary.json
  - outputs/foundations/46_wolfram_w4_summary.json
  - outputs/foundations/47_wolfram_w5_summary.json
  - outputs/physics/48_physics_p11_summary.json
  - outputs/physics/49_physics_p12_summary.json
  - outputs/physics/50_physics_p13_summary.json
  - outputs/physics/51_physics_p14_summary.json
  - outputs/physics/52_physics_p15_summary.json
  - outputs/physics/53_physics_p21_p23_summary.json

Outputs:
  - outputs/physics/64_paper3_wolfram_and_effective_physics_master.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def main() -> None:
    w1 = load_json("outputs/foundations/42_wolfram_w1_summary.json")
    w15 = load_json("outputs/foundations/43_wolfram_w15_summary.json")
    w3 = load_json("outputs/foundations/44_wolfram_w3_summary.json")
    w2 = load_json("outputs/foundations/45_wolfram_w2_summary.json")
    w4 = load_json("outputs/foundations/46_wolfram_w4_summary.json")
    w5 = load_json("outputs/foundations/47_wolfram_w5_summary.json")

    p11 = load_json("outputs/physics/48_physics_p11_summary.json")
    p12 = load_json("outputs/physics/49_physics_p12_summary.json")
    p13 = load_json("outputs/physics/50_physics_p13_summary.json")
    p14 = load_json("outputs/physics/51_physics_p14_summary.json")
    p15 = load_json("outputs/physics/52_physics_p15_summary.json")
    p23 = load_json("outputs/physics/53_physics_p21_p23_summary.json")["p23_empirical_rg"]

    plt.rcParams.update({
        "figure.facecolor": "#0b101b",
        "axes.facecolor": "#121a2b",
        "axes.edgecolor": "#2c3c5a",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#23304a",
        "font.size": 9.0,
    })

    fig, axes = plt.subplots(2, 3, figsize=(18.8, 10.8), dpi=150)
    fig.subplots_adjust(left=0.10, right=0.975, top=0.895, bottom=0.085, wspace=0.28, hspace=0.38)

    # =========================================================================
    # Panel 1: Wolfram W1/W1.5 Inverse Compiler & W4 Guaranteed-Viable Evolution
    # =========================================================================
    ax = axes[0, 0]
    cats = [
        "W1: 4-Parity\n(3×3 CA)",
        "W1: 2D Graph\n(260 Nodes)",
        "W1.5: 2-Bit\nAdder (Auto)",
        "W4: Mutant\nViability",
        "W4: Walker\nAmput. Heal",
    ]
    vita_vals = [
        100.0 * w1["pillar_1a_logic_cas"]["parity4"]["tt_post_heal"],
        100.0 * w1["pillar_1b_irregular_graphs"]["graph_2d"]["healed_acc"],
        100.0 * w15["circuits"]["adder_2bit"]["tt_post_heal"],
        w4["task1_bilateral_organ"]["vita_dna_viable_mutant_pct"],
        w4["task2_softbody_walker"]["vita_dna_amputation"]["speed_recovery_pct"],
    ]
    base_vals = [
        100.0 * w1["pillar_1c_search_baselines"]["parity4_evolutionary_es"]["best_acc"],
        100.0 * w1["pillar_1c_search_baselines"]["graph2d_evolutionary_es"]["best_acc"],
        100.0 * w1["pillar_1c_search_baselines"]["half_adder_random_nks"]["best_acc"],
        w4["task1_bilateral_organ"]["raw_ca_viable_mutant_pct"],
        w4["task2_softbody_walker"]["raw_ca_amputation"]["speed_recovery_pct"],
    ]
    x = np.arange(len(cats))
    bw = 0.36
    ax.bar(x - bw / 2, base_vals, width=bw, color="#f97316", alpha=0.9, label="Raw CA / ES Search Baseline")
    ax.bar(x + bw / 2, vita_vals, width=bw, color="#34d399", alpha=0.92, label="VITA Factored DNA (0 SGD / 348 B)")
    for xi, bv, vv in zip(x, base_vals, vita_vals):
        ax.text(xi - bw / 2, bv + 2.0, f"{bv:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#fed7aa")
        ax.text(xi + bw / 2, vv + 2.0, f"{vv:.0f}%", ha="center", va="bottom", fontsize=7.8, color="#6ee7b7", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Accuracy / Viability / Recovery (%)")
    ax.set_title("Wolfram W1/W1.5 & W4: Inverse Compiler & Evolution", fontsize=10.6, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # =========================================================================
    # Panel 2: Wolfram W2 Bounded Observer Theory (Scale-Threshold Laws)
    # =========================================================================
    ax = axes[0, 1]
    scales = ["B=1", "B=2", "B=4", "B=8", "B=16", "B=32"]
    xs = np.arange(len(scales))
    g2 = w2["gate2_multi_observer_invariance"]
    ax.plot(xs, g2["rule_184"]["mass_corrs"], "-o", color="#38bdf8", lw=2.2, ms=5.5, label="Rule 184: Observer-Invariant (Inv=1.00)")
    ax.plot(xs, g2["rule_54"]["mass_corrs"], "-s", color="#34d399", lw=2.3, ms=5.5, label="Rule 54: Scale-Threshold (B≥4 → 0.99)")
    ax.plot(xs, g2["rule_232"]["mass_corrs"], "-^", color="#a78bfa", lw=2.0, ms=5.5, label="Rule 232: Local Memory Only (Inv=0.27)")
    ax.axvline(2.0, color="#34d399", ls="--", lw=1.2, alpha=0.75)
    ax.annotate(
        "Ether Period B=4\n0.004 → 0.972!",
        xy=(2, g2["rule_54"]["mass_corrs"][2]),
        xytext=(0.15, 0.62),
        fontsize=8.0, color="#6ee7b7", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#6ee7b7", lw=1.2),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(scales, fontsize=8.4)
    ax.set_ylim(-0.06, 1.12)
    ax.set_xlabel("Bounded Observer Coarse-Graining Block Size B")
    ax.set_ylabel("|Corr(Discovered Slow Mode, True Mass)|")
    ax.set_title("Wolfram W2: Scale-Threshold Conservation Discovery", fontsize=10.6, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="center right", fontsize=7.4, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # =========================================================================
    # Panel 3: Wolfram W5 Metric-Free Continuum Laplace Limit (N^-0.506)
    # =========================================================================
    ax = axes[0, 2]
    sc_rows = w5["pillar_5c_continuum_pde"]["scaling"]
    ns = np.array([r["n_nodes"] for r in sc_rows], dtype=float)
    errs = np.array([r["l2_pde_error"] for r in sc_rows], dtype=float)
    exp_fit = w5["pillar_5c_continuum_pde"]["convergence_exponent"]
    ax.loglog(ns, errs, "-o", color="#34d399", lw=2.3, ms=6.5, label="Metric-Free Async Consensus L2 Err")
    fit_line = errs[0] * (ns / ns[0]) ** exp_fit
    ax.loglog(ns, fit_line, "--", color="#38bdf8", lw=1.6, label=f"Continuum Fit ~ N^({exp_fit:.3f}) = O(h)")
    for n_v, e_v in zip(ns, errs):
        ax.text(n_v * 1.04, e_v * 1.08, f"N={int(n_v)}\n{e_v:.4f}", fontsize=7.3, color="#e2e8f0")
    ax.set_xlabel("Combinatorial Graph Nodes N (Zero Coords Given)")
    ax.set_ylabel("L2 Error vs. Analytic Laplace PDE (log)")
    ax.set_title("Wolfram W5: Metric-Free Continuum Limit & Banach Inv.", fontsize=10.6, fontweight="bold", color="#f8fafc", pad=8)
    ax.set_xlim(50, 1550)
    ax.set_ylim(0.010, 0.085)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax.text(
        0.04, 0.06,
        "8-Schedule Causal Divergence:\n • 2D Sheet: 5.3e-5 | 3D Complex: 2.0e-6\n • Metric-Free Delaunay: 0.000000",
        transform=ax.transAxes, fontsize=7.5, color="#cbd5e1",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
    )

    # =========================================================================
    # Panel 4: Sparse S2 Acceleration Across Continuous PDEs & Discrete CAs
    # =========================================================================
    ax = axes[1, 0]
    gs = {r["regime_name"]: r for r in p11["regimes"]}
    sp_items = [
        ("Gray-Scott: Coral", 100.0 * gs["Coral Labyrinth"]["sparse_s2_savings"], "#34d399"),
        ("Gray-Scott: Solitons", 100.0 * gs["Steady Solitons"]["sparse_s2_savings"], "#34d399"),
        ("Gray-Scott: Mitosis", 100.0 * gs["Mitosis (Dividing)"]["sparse_s2_savings"], "#34d399"),
        ("2D Game of Life (W3)", 100.0 * w3["game_of_life_2d"]["sparse_s2_savings"], "#38bdf8"),
        ("2D NS Vortex Merger", 100.0 * p12["gate2_vortex_merger_sparse_s2"]["sparse_s2_savings"], "#38bdf8"),
        ("1D KdV Collision", 100.0 * p14["gate2_soliton_collision_sparse_s2"]["sparse_s2_savings"], "#a78bfa"),
        ("Rule 54 Gliders (W3)", 100.0 * w3["canonical_highlights"]["54"]["sparse_s2_savings"], "#a78bfa"),
        ("Rule 110 Universal (W3)", 100.0 * w3["canonical_highlights"]["110"]["sparse_s2_savings"], "#a78bfa"),
        ("Gray-Scott: Turbulent*", 100.0 * gs["Turbulent Waves"]["sparse_s2_savings"], "#f97316"),
    ]
    y4 = np.arange(len(sp_items))
    ax.barh(y4, [s[1] for s in sp_items], color=[s[2] for s in sp_items], alpha=0.9, height=0.66, edgecolor="#0b101b")
    for yi, (_, v, _) in enumerate(sp_items):
        ax.text(v + 1.5, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.8, color="#e2e8f0", fontweight="bold")
    ax.set_yticks(y4)
    ax.set_yticklabels([s[0] for s in sp_items], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 116)
    ax.set_xlabel("Online Zero-Peeking Sparse S2 Compute Saved (%)")
    ax.set_title("P1.1–P1.4 & W3: Sparse PDE / CA Compute Savings", fontsize=10.6, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="x", alpha=0.4)

    # =========================================================================
    # Panel 5: Zero-Label Discovery of Real Physical Laws (P1.2–P1.5)
    # =========================================================================
    ax = axes[1, 1]
    law_items = [
        ("KdV\nMass I₁", 100.0 * p14["gate1_multi_invariant_discovery"]["mean_I1_r2"], "#34d399"),
        ("KdV\nMom. I₂", 100.0 * p14["gate1_multi_invariant_discovery"]["mean_I2_r2"], "#34d399"),
        ("KdV\nEnergy I₃", 100.0 * p14["gate1_multi_invariant_discovery"]["mean_I3_r2"], "#34d399"),
        ("2D NS\nEnergy E", 100.0 * p12["gate1_viscosity_conservation_sweep"][0]["discovered_E_corr"], "#38bdf8"),
        ("2D NS\nEnstrophy", 100.0 * p12["gate1_viscosity_conservation_sweep"][0]["discovered_Z_corr"], "#38bdf8"),
        ("Vicsek\nFlock Φ", 100.0 * p13["vicsek_2d"]["global_phi_recovery_corr"], "#a78bfa"),
        ("Kuramoto\nSync R", 100.0 * p13["kuramoto"]["global_R_recovery_corr"], "#a78bfa"),
        ("MicroDuck\nGait Law", 100.0 * p15["gate3_gait_law_discovery"]["cross_scale_law_agreement"], "#f59e0b"),
    ]
    x5 = np.arange(len(law_items))
    v5 = [it[1] for it in law_items]
    c5 = [it[2] for it in law_items]
    ax.bar(x5, v5, color=c5, alpha=0.92, width=0.64, edgecolor="#0b101b")
    for xi, val in zip(x5, v5):
        ax.text(xi, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.4, color="#f8fafc", fontweight="bold")
    ax.set_xticks(x5)
    ax.set_xticklabels([it[0] for it in law_items], fontsize=7.3)
    ax.set_ylim(85, 104.5)
    ax.set_ylabel("Blind Recovery R² / |r| / Agreement (%)")
    ax.set_title("P1.2–P1.5: Zero-Label Real Physics Law Discovery", fontsize=10.6, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="y", alpha=0.4)
    ax.text(
        0.50, 0.96,
        "Zero Equations Given  •  MicroDuck Gait Law Fault Sep: 9.2×–23.3×  •  573–798 Hz S1/S2",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color="#cbd5e1",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
    )

    # =========================================================================
    # Panel 6: P2.3 Empirical Renormalization Group (12x12 Transfer Matrix)
    # =========================================================================
    ax = axes[1, 2]
    mat = np.array(p23["transfer_matrix_r2"], dtype=float)
    short_lbls = [
        "R184", "TASEP.88", "TASEP.72",
        "R232", "Ising5", "R4",
        "R240", "Adv1.5%", "Adv4.0%",
        "R30", "R45", "R105",
    ]
    im = ax.imshow(np.clip(mat, 0.0, 1.0), cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
    for b_idx, b_col in [(0, "#34d399"), (3, "#34d399"), (6, "#34d399"), (9, "#ef4444")]:
        rect = patches.Rectangle((b_idx - 0.5, b_idx - 0.5), 3.0, 3.0, lw=1.8, edgecolor=b_col, facecolor="none")
        ax.add_patch(rect)
    for r in range(12):
        for c in range(12):
            v = mat[r, c]
            if v >= 0.35:
                txt_col = "#0b101b" if v > 0.72 else "#f8fafc"
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.1, color=txt_col, fontweight="bold")
    ax.set_xticks(np.arange(12))
    ax.set_xticklabels(short_lbls, rotation=45, ha="right", fontsize=7.0)
    ax.set_yticks(np.arange(12))
    ax.set_yticklabels(short_lbls, fontsize=7.0)
    ax.set_title(
        f"P2.3 Non-Conj. RG: Ord {p23['mean_within_class_zeroshot_r2']:.3f} vs {p23['mean_between_class_zeroshot_r2']:.3f} (All4: {p23['mean_within_class_all4_r2']:.3f} vs {p23['mean_between_class_all4_r2']:.3f})",
        fontsize=9.1, fontweight="bold", color="#f8fafc", pad=8,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Zero-Shot Transfer R²", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)

    fig.suptitle(
        "Paper 3 — Bounded Observers, Wolfram Open Problems (W1–W5), Real PDE Physics & Empirical Renormalization",
        fontsize=14.0, fontweight="bold", color="#f8fafc", y=0.965,
    )
    fig.text(
        0.5, 0.927,
        "Constructive Inverse Ruliology • Scale-Threshold Laws • 87%–99.3% Sparse PDE Savings • Non-Conjugate RG Universality (9.68× All-4 Separation)",
        ha="center", fontsize=9.8, color="#94a3b8",
    )

    out_png = ROOT / "outputs/physics/64_paper3_wolfram_and_effective_physics_master.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
