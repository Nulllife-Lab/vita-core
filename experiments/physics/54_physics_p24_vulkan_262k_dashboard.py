"""
VITA Level 2 Physics (P2.4): Native Rust + wgpu (Vulkan) 262,144-Universe Dashboard
===================================================================================
Reads outputs/physics/54_physics_p24_262k_vulkan_summary.json produced by the native
Rust + wgpu Vulkan compute binary (src/physics/rust_ruliology/src/main.rs), measures
a direct Python NumPy CPU baseline on identical 32x32 x 64-step Life-like rules for
exact hardware speedup comparison, simulates live 44x44 snapshots of the top GPU-
discovered 2D particle universes alongside Conway's Game of Life, and saves:
  - outputs/physics/54_physics_p24_262k_vulkan_scanner.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def simulate_lifelike_grid(rule_id: int, size: int = 44, steps: int = 72, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a 2D outer-totalistic Life-like rule and return (final_grid, 2step_motion_mask)."""
    b_mask = np.array([(rule_id >> k) & 1 for k in range(9)], dtype=np.uint8)
    s_mask = np.array([(rule_id >> (k + 9)) & 1 for k in range(9)], dtype=np.uint8)
    rng = np.random.default_rng(seed)
    g = (rng.random((size, size)) < 0.30).astype(np.uint8)
    prev1 = g.copy()
    prev2 = g.copy()
    for _ in range(steps):
        n = (
            np.roll(g, 1, 0)
            + np.roll(g, -1, 0)
            + np.roll(g, 1, 1)
            + np.roll(g, -1, 1)
            + np.roll(np.roll(g, 1, 0), 1, 1)
            + np.roll(np.roll(g, 1, 0), -1, 1)
            + np.roll(np.roll(g, -1, 0), 1, 1)
            + np.roll(np.roll(g, -1, 0), -1, 1)
        )
        nxt = np.where(g == 1, s_mask[n], b_mask[n]).astype(np.uint8)
        prev2 = prev1
        prev1 = g
        g = nxt
    motion = (g ^ prev2).astype(np.uint8)
    return g, motion


def benchmark_numpy_cpu_baseline(n_rules: int = 16, steps: int = 200, trials: int = 2) -> float:
    """Measure exact Python NumPy CPU throughput (universes/sec) on identical 32x32 x 200-step x 2-trial rules."""
    t0 = time.perf_counter()
    for rid in range(6152, 6152 + n_rules):
        for tr in range(trials):
            simulate_lifelike_grid(rid, size=32, steps=steps, seed=7 + tr * 13)
    dt = max(1e-6, time.perf_counter() - t0)
    return float(n_rules / dt)


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    summary_path = out_dir / "54_physics_p24_262k_vulkan_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing Vulkan summary JSON: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    cpu_ups = benchmark_numpy_cpu_baseline(n_rules=16, steps=int(data["steps_per_universe"]), trials=2)
    gpu_ups = float(data["universes_per_sec"])
    speedup = gpu_ups / max(1e-6, cpu_ups)
    est_cpu_262k_s = 262144.0 / max(1e-6, cpu_ups)

    # Persist CPU baseline & measured hardware speedup back into summary JSON
    data["cpu_numpy_universes_per_sec"] = round(cpu_ups, 1)
    data["vulkan_speedup_vs_numpy_cpu"] = round(speedup, 1)
    data["estimated_cpu_262k_time_s"] = round(est_cpu_262k_s, 1)
    summary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Loaded 262,144-universe Vulkan scan ({data['adapter_name']} / {data['adapter_backend']})")
    print(f"  GPU Scan Time : {data['gpu_scan_time_s']:.4f} s ({gpu_ups:,.0f} universes/sec | {data['billion_cell_updates_per_sec']:.2f} GCUPS)")
    print(f"  CPU Baseline  : {cpu_ups:,.1f} universes/sec (est. {est_cpu_262k_s:.1f} s for 262,144 rules)")
    print(f"  Vulkan Speedup: {speedup:,.1f}x faster than Python NumPy CPU!")

    # -----------------------------------------------------------------------
    # 6-Panel Dark-Theme Scientific Dashboard
    # -----------------------------------------------------------------------
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    fig = plt.figure(figsize=(18.6, 11.4), facecolor=bg_c)
    fig.suptitle(
        f"VITA Level 2 Physics (P2.4): Native Rust + wgpu (Vulkan) 262,144-Universe Ruliology Super-Scanner\n"
        f"{data['adapter_name']} ({data['adapter_backend']}) • ALL 262,144 2D Life-Like Universes in {data['gpu_scan_time_s']:.3f} s "
        f"({gpu_ups:,.0f} univ/s • {data['billion_cell_updates_per_sec']:.2f}B cell-updates/s • {speedup:,.0f}× vs CPU)",
        color=txt_c,
        fontsize=13.8,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.88, bottom=0.07, wspace=0.23, hspace=0.31)

    # --- Panel 1 (Top-Left): Complete 262,144-Universe 2D Phase Atlas ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    atlas = data["phase_atlas_sample"]
    cls_styles = {
        1: ("C1 Dead/Uniform", "#6e7681", 10, 0.55),
        2: ("C2 Frozen/Periodic", "#58a6ff", 11, 0.65),
        3: ("C3 Chaos/Strobe", "#f85149", 10, 0.50),
        4: ("C4 Particles/Gliders", "#3fb950", 18, 0.85),
    }
    for cid in [1, 2, 3, 4]:
        lbl, col, sz, alp = cls_styles[cid]
        pts = [p for p in atlas if p["class_id"] == cid]
        if pts:
            ax1.scatter(
                [p["act2"] for p in pts],
                [p["ether_frac"] for p in pts],
                c=col,
                s=sz,
                alpha=alp,
                edgecolors="none",
                label=lbl,
            )
    # Highlight Conway's Game of Life (B3/S23)
    conway = next((r for r in data["iconic_blind_ranks"] if r["rule_id"] == 6152), None)
    if conway is not None:
        ax1.scatter(
            [conway["act2"]],
            [conway["ether_frac"]],
            c="#ffd700",
            marker="*",
            s=190,
            edgecolors="#0d1117",
            lw=0.8,
            zorder=8,
            label=f"Conway Life (#{conway['rank']:,})",
        )
    ax1.set_title("Exhaustive 262,144-Universe 2D Phase Atlas", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax1.set_xlabel("2-Step Moving Wound Activity (act2)", color=sub_c, fontsize=9)
    ax1.set_ylabel("Quiet-Ether Spatial Fraction (↑ = Localized)", color=sub_c, fontsize=9)
    ax1.set_xlim(-0.02, 0.60)
    ax1.set_ylim(-0.04, 1.06)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="upper right", fontsize=7.5, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Exact 262,144-Universe Taxonomy Counts ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    cc = data["class_counts"]
    c_labels = ["C3: Chaos /\nVacuum Strobe", "C2: Frozen /\nPeriodic", "C4: Localized\nParticles/Gliders", "C1: Dead /\nUniform"]
    c_vals = [
        cc["class_3_chaos_strobe"],
        cc["class_2_frozen_periodic"],
        cc["class_4_particles_gliders"],
        cc["class_1_dead_uniform"],
    ]
    c_cols = ["#f85149", "#58a6ff", "#3fb950", "#6e7681"]
    y2 = np.arange(len(c_labels))
    bars2 = ax2.barh(y2, c_vals, height=0.55, color=c_cols)
    for b, val in zip(bars2, c_vals):
        pct = 100.0 * val / 262144.0
        ax2.text(
            val + 2500,
            b.get_y() + b.get_height() / 2,
            f"{val:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            color=txt_c,
            fontsize=8.3,
            fontweight="bold",
        )
    ax2.set_title("Exact Taxonomy of ALL 262,144 2D Universes", color=txt_c, fontsize=10.6, fontweight="bold", pad=8)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(c_labels, color=sub_c, fontsize=8.3)
    ax2.set_xlabel("Number of 2D Outer-Totalistic Universes (Sum = 262,144)", color=sub_c, fontsize=8.8)
    ax2.set_xlim(0, max(c_vals) * 1.33)
    ax2.invert_yaxis()
    ax2.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax2.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Blind Rediscovery Ranks Out of ALL 262,144 Rules ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    iconics = data["iconic_blind_ranks"]
    ic_lbls = [f"{r['name']}\n({r['rule_str']})" for r in iconics]
    ic_scores = [100.0 - r["percentile"] for r in iconics]
    ic_ranks = [r["rank"] for r in iconics]
    ic_pcts = [r["percentile"] for r in iconics]
    y3 = np.arange(len(iconics))
    cols3 = ["#3fb950" if p <= 2.0 else "#58a6ff" if p <= 5.0 else "#f0883e" for p in ic_pcts]
    bars3 = ax3.barh(y3, ic_scores, height=0.58, color=cols3)
    ax3.axvline(95.0, color="#ffd700", ls="--", lw=1.1)
    for b, rk, pc, sc in zip(bars3, ic_ranks, ic_pcts, ic_scores):
        ax3.text(
            sc - 1.5 if sc > 60 else sc + 1.5,
            b.get_y() + b.get_height() / 2,
            f"#{rk:,} (Top {pc:.2f}%)",
            va="center",
            ha="right" if sc > 60 else "left",
            color="#0d1117" if sc > 60 else txt_c,
            fontsize=7.6,
            fontweight="bold",
        )
    ax3.set_title("Blind Rediscovery Out of ALL 262,144 Universes", color=txt_c, fontsize=10.5, fontweight="bold", pad=8)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(ic_lbls, color=sub_c, fontsize=7.5)
    ax3.set_xlabel("Blind Percentile Out of 262,144 (Higher = Better)", color=sub_c, fontsize=8.6)
    ax3.set_xlim(0, 104)
    ax3.invert_yaxis()
    ax3.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax3.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panels 4 & 5 (Bottom-Left + Bottom-Mid): Live 44x44 Gallery of Top Discovered Particle Universes + Conway Life ---
    gs_gal = gs[1, 0:2].subgridspec(1, 4, wspace=0.10)
    top3 = data["top_30_discovered_universes"][:3]
    gallery_items = [
        (top3[0]["rule_id"], f"#1 Discovered\n{top3[0]['rule_str']}\nScore={top3[0]['particle_score']:.3f}", "#ffd700"),
        (top3[1]["rule_id"], f"#2 Discovered\n{top3[1]['rule_str']}\nScore={top3[1]['particle_score']:.3f}", "#3fb950"),
        (top3[2]["rule_id"], f"#3 Discovered\n{top3[2]['rule_str']}\nScore={top3[2]['particle_score']:.3f}", "#3fb950"),
        (6152, f"Conway Life (#{conway['rank']:,})\nB3/S23\nScore={conway['particle_score']:.3f}", "#58a6ff"),
    ]
    for idx_g, (rid_g, title_g, bcol_g) in enumerate(gallery_items):
        axg = fig.add_subplot(gs_gal[0, idx_g])
        axg.set_facecolor(bg_c)
        grid_f, mot_f = simulate_lifelike_grid(rid_g, size=44, steps=75, seed=19)
        # RGB image: dark ether (#0d1117), static/still-life (#3b526b), active moving particles (#3fb950 / #ffd700)
        rgb = np.zeros((44, 44, 3), dtype=np.float32)
        rgb[:, :] = np.array([13, 17, 23], dtype=np.float32) / 255.0
        static_m = (grid_f == 1) & (mot_f == 0)
        moving_m = mot_f == 1
        rgb[static_m] = np.array([88, 166, 255], dtype=np.float32) / 255.0
        rgb[moving_m] = np.array([255, 215, 0], dtype=np.float32) / 255.0
        axg.imshow(rgb, interpolation="nearest")
        axg.set_title(title_g, color=bcol_g, fontsize=8.8, fontweight="bold", pad=6)
        axg.set_xticks([])
        axg.set_yticks([])
        for sp in axg.spines.values():
            sp.set_edgecolor(bcol_g)
            sp.set_linewidth(1.5)

    # --- Panel 6 (Bottom-Right): Hardware Speedup & Throughput (Vulkan GPU vs NumPy CPU) ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    hw_labels = [f"Native Rust + wgpu\nVulkan ({data['adapter_name'].replace('AMD ', '')})", "Python NumPy\nCPU Baseline"]
    hw_vals = [gpu_ups, cpu_ups]
    hw_cols = ["#3fb950", "#f85149"]
    x6 = np.arange(2)
    bars6 = ax6.bar(x6, hw_vals, width=0.48, color=hw_cols)
    ax6.set_yscale("log")
    for b, val in zip(bars6, hw_vals):
        ax6.text(
            b.get_x() + b.get_width() / 2,
            val * 1.35,
            f"{val:,.0f}\nuniv/sec",
            ha="center",
            va="bottom",
            color=txt_c,
            fontsize=8.6,
            fontweight="bold",
        )
    ax6.set_ylim(10, gpu_ups * 14.0)
    ax6.set_xticks(x6)
    ax6.set_xticklabels(hw_labels, color=sub_c, fontsize=8.2)
    ax6.set_ylabel("Throughput (Universes / sec, Log Scale)", color=sub_c, fontsize=8.8)
    ax6.set_title(f"Vulkan GPU Super-Scanner Speedup ({speedup:,.0f}×)", color=txt_c, fontsize=10.5, fontweight="bold", pad=8)
    ax6.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax6.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax6.text(
        0.97,
        0.58,
        f"ALL 262,144 Rules:\n{data['gpu_scan_time_s']:.3f} s GPU vs. {est_cpu_262k_s/60.0:.1f} min CPU\n"
        f"{data['total_cell_updates']/1e9:.1f}B Cell Updates\n{data['billion_cell_updates_per_sec']:,.0f} GCUPS",
        transform=ax6.transAxes,
        ha="right",
        va="center",
        color="#ffd700",
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=bg_c, edgecolor="#ffd700", alpha=0.92),
    )
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    out_png = out_dir / "54_physics_p24_262k_vulkan_scanner.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P2.4 Vulkan 262,144-universe dashboard -> {out_png}")


if __name__ == "__main__":
    main()
