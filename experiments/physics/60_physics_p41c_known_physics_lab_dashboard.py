"""
VITA Level 4 Physics (P4.1C): Known-Physics Laboratory Dashboard
================================================================
Reads outputs/physics/60_physics_p41c_known_physics_lab_summary.json produced by
src/physics/rust_ruliology/src/bin/vita_known_physics_lab.rs and generates a
6-panel dark-theme scientific dashboard auditing 5 real laws of physics inside
our discovered 3+1D rule universes vs. Flat 3D Cubic Z^3 and Wolfram 2D Sheet:
  - outputs/physics/60_physics_p41c_known_physics_lab.png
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
    summary_path = out_dir / "60_physics_p41c_known_physics_lab_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing P4.1C summary JSON: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    reps = data["reports"]

    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    style_map = {
        "Evo_#1 (2.26T)": ("#ffd700", "-", 2.2, "o"),
        "Evo_#2 (2.26T)": ("#3fb950", "-", 1.9, "s"),
        "Evo_#5 (2.26T)": ("#58a6ff", "-", 1.9, "^"),
        "HG_712519 (1M)": ("#f0883e", "-", 2.0, "D"),
        "Flat_3D_Cubic_Z3": ("#ffffff", "--", 2.0, "x"),
        "Random_ER_Null": ("#f85149", "-.", 2.2, "P"),
        "Wolfram_2D_Sheet": ("#a371f7", ":", 1.8, "v"),
    }

    fig = plt.figure(figsize=(19.2, 11.8), facecolor=bg_c)
    fig.suptitle(
        f"VITA Level 4 Physics (P4.1C): Null-Controlled Five-Law Physics Audit Inside Discovered 3+1D Rule Universes\n"
        f"Exact Diffusion (d_s) • Ricci-Degree Null Check • Two-Defect Shift • Dispersive Wave Impulse • Static Walk Trap ({data['elapsed_s']:.2f} s)",
        color=txt_c,
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.975, top=0.88, bottom=0.07, wspace=0.26, hspace=0.33)

    # --- Panel 1 (Top-Left): Test 1 — Exact Heat-Kernel Spectral Dimension d_s(tau) ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    ax1.axhline(3.0, color="#ffd700", ls="--", lw=1.0, alpha=0.6)
    ax1.axhline(2.0, color="#a371f7", ls=":", lw=1.0, alpha=0.6)
    for r in reps:
        col, ls, lw, mk = style_map.get(r["name"], ("#ffffff", "-", 1.5, "o"))
        d = r["diffusion"]
        ax1.plot(
            d["tau_grid"],
            d["spectral_dim_curve"],
            color=col,
            ls=ls,
            lw=lw,
            label=f"{r['name']} (d_s={d['asymptotic_spectral_dim_ds']:.2f}, d_w={d['walk_dimension_dw']:.2f})",
        )
    ax1.set_title("Test 1: Einstein Diffusion & Spectral Dimension d_s(τ)", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax1.set_xlabel("Diffusion Time τ (Exact Lazy Random Walk Steps)", color=sub_c, fontsize=8.8)
    ax1.set_ylabel("Spectral Dimension d_s(τ) = −2 d(ln P)/d(ln τ)", color=sub_c, fontsize=8.8)
    ax1.set_ylim(1.0, 5.2)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="upper right", fontsize=6.9, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Test 2 — Discrete Einstein Curvature vs. Topological Mass-Energy ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    ax2.axhline(0.0, color="#ffffff", ls="--", lw=1.0, alpha=0.5, label="Flat Z³ Vacuum (R = 0)")
    for r in reps:
        if r["name"] == "Flat_3D_Cubic_Z3":
            continue
        col, ls, lw, mk = style_map.get(r["name"], ("#ffffff", "-", 1.5, "o"))
        ei = r["einstein"]
        ax2.plot(
            ei["degree_bins"],
            ei["ricci_by_degree"],
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=4.0,
            label=f"{r['name']} (r={ei['pearson_r_ricci_vs_mass']:+.2f}, R²={ei['einstein_linear_r2']:.2f})",
        )
    ax2.set_title("Test 2: Ricci R(v) vs. deg(v) [ER Null Control: r = −0.74!]", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax2.set_xlabel("Local Vertex Degree deg(v) (Sparse-Graph Tautology Check)", color=sub_c, fontsize=8.8)
    ax2.set_ylabel("Mean Exact W₁ Ollivier-Ricci Curvature R(v)", color=sub_c, fontsize=8.8)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower left", fontsize=6.9, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Test 3 — Force Distance-Decay Law Δd_grav(r_0) ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    ax3.axhline(0.0, color="#ffffff", ls="--", lw=1.1, alpha=0.6, label="Zero Net Interaction (Δd = 0)")
    for r in reps:
        if r["name"] in ("Flat_3D_Cubic_Z3", "Random_ER_Null"):
            continue
        col, ls, lw, mk = style_map.get(r["name"], ("#ffffff", "-", 1.5, "o"))
        fl = r["force_law"]
        vals_pct = [v * 100.0 for v in fl["delta_grav_by_r0"]]
        ax3.plot(
            fl["r0_values"],
            vals_pct,
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=4.5,
            label=f"{r['name']} (near={fl['near_field_mean']*100:+.1f}%→far={fl['far_field_mean']*100:+.1f}%)",
        )
    ax3.set_title("Test 3: Force vs. Distance Law Δd_grav(r₀) (r₀ = 2..8)", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax3.set_xlabel("Initial Geodesic Separation r₀ Between Two Defects (Hops)", color=sub_c, fontsize=8.8)
    ax3.set_ylabel("Controlled Geodesic Shift Δd_grav (%) [− = Attraction]", color=sub_c, fontsize=8.6)
    ax3.set_xticks(range(2, 9))
    ax3.tick_params(colors=sub_c, labelsize=8)
    ax3.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax3.legend(loc="best", fontsize=6.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 4 (Bottom-Left): Test 4 — Symplectic Wave Intensity Decay I(r) ~ 1/r^gamma ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    for r in reps:
        col, ls, lw, mk = style_map.get(r["name"], ("#ffffff", "-", 1.5, "o"))
        wl = r["wave_law"]
        rs = np.array(wl["shell_radii"], dtype=float)
        iv = np.array(wl["peak_intensity_by_r"], dtype=float)
        mask = iv > 1e-12
        ax4.plot(
            rs[mask],
            iv[mask],
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=4.2,
            label=f"{r['name']} (γ={wl['intensity_decay_exponent_gamma']:.2f}, R²={wl['power_law_r2']:.2f})",
        )
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_title("Test 4: Symplectic Wave Intensity Law I(r) ∝ 1/r^γ (Log-Log)", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax4.set_xlabel("Geodesic Shell Radius r (Log Scale)", color=sub_c, fontsize=8.8)
    ax4.set_ylabel("Peak Wave Intensity I_peak(r) (Log Scale)", color=sub_c, fontsize=8.8)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="lower left", fontsize=6.9, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Test 5 — Mass-Induced Signal Trapping (Event-Horizon Analogue) ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(panel_c)
    for r in reps:
        col, ls, lw, mk = style_map.get(r["name"], ("#ffffff", "-", 1.5, "o"))
        hz = r["horizon"]
        # Normalize to M=0 escape probability to show exact relative trapping factor!
        p0 = max(1e-6, hz["escape_prob_by_mass"][0])
        rel = [p / p0 for p in hz["escape_prob_by_mass"]]
        ax5.plot(
            hz["mass_levels"],
            rel,
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=4.5,
            label=f"{r['name']} (M=18 Escape={hz['trapping_ratio_m18_vs_m0']:.2f}×)",
        )
    ax5.axhline(1.0, color=sub_c, ls="--", lw=1.0, alpha=0.5)
    ax5.set_title("Test 5: Static Degree-Volume Walk Trap [ER Null: 78%!]", color=txt_c, fontsize=10.1, fontweight="bold", pad=8)
    ax5.set_xlabel("Statically Attached Vertices M in 1-Hop Ball (Null Control Check)", color=sub_c, fontsize=8.8)
    ax5.set_ylabel("Relative Escape Probability P_esc(M) / P_esc(0) (↓ = Trapped)", color=sub_c, fontsize=8.5)
    ax5.set_ylim(0.0, 1.15)
    ax5.tick_params(colors=sub_c, labelsize=8)
    ax5.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax5.legend(loc="lower left", fontsize=6.7, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax5.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 6 (Bottom-Right): Null-Controlled 5-Test Matrix (7 Universes x 5 Tests) ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    law_cols = ["3D Diff.\n(d_s≈3)", "Ricci-Deg\n(ER Taut.)", "Force\nDecay", "Impulse γ\n(Z³=3.24)", "Static Trap\n(ER=78%)"]
    mat = np.zeros((len(reps), 5), dtype=float)
    cell_txt = []
    for i, r in enumerate(reps):
        ds = r["diffusion"]["asymptotic_spectral_dim_ds"]
        s1 = float(np.exp(-0.5 * ((ds - 3.0) / 0.65) ** 2))
        r_ein = r["einstein"]["pearson_r_ricci_vs_mass"]
        s2 = 1.0 if r["name"] == "Flat_3D_Cubic_Z3" else float(np.clip(-r_ein, 0.0, 1.0))
        fl = r["force_law"]
        is_static_ctrl = r["name"] in ("Flat_3D_Cubic_Z3", "Random_ER_Null")
        s3 = 0.0 if is_static_ctrl else (0.9 if (fl["decays_with_distance"] and fl["near_field_mean"] < -0.02) else 0.5 if fl["decays_with_distance"] else 0.2)
        gam = r["wave_law"]["intensity_decay_exponent_gamma"]
        wr2 = r["wave_law"]["power_law_r2"]
        s4 = float(np.clip(wr2 * np.exp(-0.5 * ((gam - 3.24) / 0.90) ** 2), 0.0, 1.0))
        tr = r["horizon"]["trapping_ratio_m18_vs_m0"]
        s5 = float(np.clip(1.0 - tr, 0.0, 1.0))
        mat[i] = [s1, s2, s3, s4, s5]
        cell_txt.append([
            f"d_s={ds:.2f}",
            "R≡0" if r["name"] == "Flat_3D_Cubic_Z3" else f"r={r_ein:+.2f}",
            "N/A" if is_static_ctrl else ("YES" if fl["decays_with_distance"] else "FLAT"),
            f"γ={gam:.2f}",
            f"{(1.0-tr)*100:.0f}%",
        ])

    im6 = ax6.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    for i in range(len(reps)):
        for j in range(5):
            v = mat[i, j]
            ax6.text(j, i, cell_txt[i][j], ha="center", va="center", color="#0d1117" if v > 0.62 else txt_c, fontsize=7.4, fontweight="bold")
    ax6.set_xticks(range(5))
    ax6.set_xticklabels(law_cols, color=sub_c, fontsize=7.8)
    ax6.set_yticks(range(len(reps)))
    ax6.set_yticklabels([r["name"] for r in reps], color=sub_c, fontsize=7.6)
    ax6.set_title("Null-Controlled 5-Test Matrix (ER Null Exposes Tautologies)", color=txt_c, fontsize=10.0, fontweight="bold", pad=8)
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    out_png = out_dir / "60_physics_p41c_known_physics_lab.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P4.1C Known-Physics Lab dashboard -> {out_png}")


if __name__ == "__main__":
    main()
