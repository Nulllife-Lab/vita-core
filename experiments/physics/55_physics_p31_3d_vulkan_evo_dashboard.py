"""
VITA Level 3 Physics (P3.1): Evolutionary Vulkan 3D Life-Like Universe Dashboard
================================================================================
Reads outputs/physics/55_physics_p31_3d_vulkan_evo_summary.json produced by
src/physics/rust_ruliology/src/bin/vita_ruliology_3d_evo.rs, benchmarks an exact
Python 3D NumPy CPU baseline (16x16x16, 26-neighbor Moore torus, 72 steps),
simulates live 3D snapshots of the top GPU-evolved 3D universes vs. Carter Bays'
iconic 3D Life rules, and saves:
  - outputs/physics/55_physics_p31_3d_vulkan_evo.png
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


def simulate_3d_lifelike(
    born_mask: int,
    surv_mask: int,
    size: int = 16,
    steps: int = 72,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 16x16x16 periodic 3D 26-neighbor Moore-neighborhood cellular automaton."""
    b_lut = np.array([(born_mask >> k) & 1 for k in range(27)], dtype=np.uint8)
    s_lut = np.array([(surv_mask >> k) & 1 for k in range(27)], dtype=np.uint8)
    rng = np.random.default_rng(seed)
    g = (rng.random((size, size, size)) < 0.22).astype(np.uint8)
    prev1 = g.copy()
    prev2 = g.copy()
    for _ in range(steps):
        # Separable 3-axis 3x3x3 sum minus self = exact 26-neighbor Moore count!
        sx = np.roll(g, 1, axis=0) + g + np.roll(g, -1, axis=0)
        sxy = np.roll(sx, 1, axis=1) + sx + np.roll(sx, -1, axis=1)
        sxyz = np.roll(sxy, 1, axis=2) + sxy + np.roll(sxy, -1, axis=2)
        n = sxyz - g
        nxt = np.where(g == 1, s_lut[n], b_lut[n]).astype(np.uint8)
        prev2 = prev1
        prev1 = g
        g = nxt
    motion = (g ^ prev2).astype(np.uint8)
    return g, motion


def benchmark_3d_cpu_baseline(n_rules: int = 10, steps: int = 72) -> float:
    t0 = time.perf_counter()
    for i in range(n_rules):
        simulate_3d_lifelike(1 << 5, (1 << 4) | (1 << 5), size=16, steps=steps, seed=10 + i)
    dt = max(1e-6, time.perf_counter() - t0)
    return float(n_rules / dt)


def main() -> None:
    out_dir = ROOT / "outputs" / "physics"
    summary_path = out_dir / "55_physics_p31_3d_vulkan_evo_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing P3.1 JSON summary: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    cpu_ups = benchmark_3d_cpu_baseline(n_rules=10, steps=int(data["steps_per_universe"]))
    gpu_ups = float(data["universes_per_sec"])
    speedup = gpu_ups / max(1e-6, cpu_ups)
    est_cpu_s = float(data["total_universes_evaluated"]) / max(1e-6, cpu_ups)

    data["cpu_numpy_3d_universes_per_sec"] = round(cpu_ups, 2)
    data["vulkan_3d_speedup_vs_numpy_cpu"] = round(speedup, 1)
    data["estimated_cpu_102k_time_s"] = round(est_cpu_s, 1)
    summary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Loaded P3.1 3D Vulkan Evo ({data['adapter_name']} / {data['adapter_backend']})")
    print(f"  Evaluated {data['total_universes_evaluated']:,} 3D rules in {data['total_gpu_time_s']:.3f} s ({gpu_ups:,.0f} univ/s | {data['billion_voxel_updates_per_sec']:.2f}B vox/s)")
    print(f"  3D CPU Baseline: {cpu_ups:.2f} univ/s -> Vulkan Speedup: {speedup:,.0f}x!")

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
        f"VITA Level 3 Physics (P3.1): Evolutionary Vulkan 3D Life-Like Universe Hunter (2^54 ≈ 1.8×10¹⁶ Rule Space)\n"
        f"{data['adapter_name']} ({data['adapter_backend']}) • {data['total_universes_evaluated']:,} 3D Universes (16³ × 72 steps) in {data['total_gpu_time_s']:.3f} s "
        f"({data['billion_voxel_updates_per_sec']:.1f}B 26-nbr voxel/s • {speedup:,.0f}× vs CPU)",
        color=txt_c,
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.88, bottom=0.065, wspace=0.30, hspace=0.31)

    # --- Panel 1 (Top-Left): Evolutionary Trajectory Across 25 Generations ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    hist = data["generation_history"]
    gens = [h["generation"] for h in hist]
    ax1.plot(gens, [h["best_pscore"] for h in hist], color="#ffd700", lw=2.3, marker="o", ms=3.5, label="Generation Best")
    ax1.plot(gens, [h["top32_mean_pscore"] for h in hist], color="#3fb950", lw=2.1, marker="s", ms=3.0, label="Top-32 Elite Mean")
    ax1.plot(gens, [h["pop_mean_pscore"] for h in hist], color="#58a6ff", lw=1.8, ls="--", label="Full Population Mean (4,096)")
    ax1.set_title(
        f"Evolutionary Lift in 2^54 3D Space (Mean Lift: {data['evolutionary_mean_lift']:.1f}×)",
        color=txt_c,
        fontsize=10.3,
        fontweight="bold",
        pad=8,
    )
    ax1.set_xlabel("Evolutionary Generation (4,096 3D Universes / Gen)", color=sub_c, fontsize=8.8)
    ax1.set_ylabel("Unsupervised 3D Particle Richness Score", color=sub_c, fontsize=8.8)
    ax1.set_ylim(-0.02, max(0.85, max(h["best_pscore"] for h in hist) * 1.15))
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="lower right", fontsize=7.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Gen-0 Random vs Gen-24 Evolved 3D Phase Shift ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    atlas = data["atlas_points"]
    g0_pts = [p for p in atlas if p["phase"] == "gen0_random"]
    gf_pts = [p for p in atlas if p["phase"] == "gen24_evolved"]
    ax2.scatter(
        [p["act2"] for p in g0_pts],
        [p["ether_frac"] for p in g0_pts],
        c="#f85149",
        s=14,
        alpha=0.42,
        edgecolors="none",
        label="Gen 0: Random 54-bit 3D Rules",
    )
    ax2.scatter(
        [p["act2"] for p in gf_pts],
        [p["ether_frac"] for p in gf_pts],
        c="#3fb950",
        s=18,
        alpha=0.72,
        edgecolors="none",
        label="Gen 24: GPU-Evolved 3D Particle Rules",
    )
    # Highlight top evolved + Carter Bays 3D Life
    top1 = data["top_15_evolved_3d_universes"][0]
    ax2.scatter([top1["act2"]], [top1["ether_frac"]], c="#ffd700", marker="*", s=190, edgecolors="#0d1117", lw=0.7, zorder=8, label="Top Evolved 3D Rule")
    bays = data["canonical_3d_benchmarks"][0]
    ax2.scatter([bays["act2"]], [bays["ether_frac"]], c="#58a6ff", marker="D", s=70, edgecolors="#0d1117", lw=0.7, zorder=8, label="Bays 3D Life (4555)")
    ax2.set_title("3D Phase Migration: Random Chaos → Goldilocks Ridge", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax2.set_xlabel("3D 2-Step Moving Wound Activity (act2)", color=sub_c, fontsize=8.8)
    ax2.set_ylabel("3D Quiet-Ether Octant Fraction (64 4³ Cubes)", color=sub_c, fontsize=8.8)
    ax2.set_xlim(-0.02, 0.56)
    ax2.set_ylim(-0.04, 1.06)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="upper right", fontsize=7.4, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Held-Out 4-Soup Benchmark (Top Evolved vs Canonical 3D Life) ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel_c)
    top4 = data["top_15_evolved_3d_universes"][:4]
    canon = data["canonical_3d_benchmarks"][:4]
    items = [(f"GPU-Evolved #{r['rank']}", r["particle_score"], "#3fb950") for r in top4] + [
        (r["name"].replace(" (B5,6,7/S5,6,7,8)", ""), r["particle_score"], "#58a6ff") for r in canon
    ]
    y3 = np.arange(len(items))
    vals3 = [it[1] for it in items]
    bars3 = ax3.barh(y3, vals3, height=0.58, color=[it[2] for it in items])
    vmax3 = max(0.5, max(vals3))
    for b, val in zip(bars3, vals3):
        ax3.text(
            val + vmax3 * 0.02,
            b.get_y() + b.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            color=txt_c,
            fontsize=7.8,
            fontweight="bold",
        )
    ax3.set_title("4-Soup Held-Out Score: GPU-Evolved vs. Human 3D Life", color=txt_c, fontsize=10.2, fontweight="bold", pad=8)
    ax3.set_yticks(y3)
    ax3.set_yticklabels([it[0] for it in items], color=sub_c, fontsize=7.4)
    ax3.set_xlabel("Held-Out 3D Particle Richness Score", color=sub_c, fontsize=8.6)
    ax3.set_xlim(0, vmax3 * 1.24)
    ax3.invert_yaxis()
    ax3.tick_params(axis="x", colors=sub_c, labelsize=8)
    ax3.grid(axis="x", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panels 4 & 5 (Bottom-Left + Mid): Live 16x16x16 3D Voxel Renders! ---
    gs_3d = gs[1, 0:2].subgridspec(1, 3, wspace=0.06)
    r_show = [
        (data["top_15_evolved_3d_universes"][0], f"#1 GPU-Evolved 3D\nScore={data['top_15_evolved_3d_universes'][0]['particle_score']:.3f}", "#ffd700"),
        (data["top_15_evolved_3d_universes"][1], f"#2 GPU-Evolved 3D\nScore={data['top_15_evolved_3d_universes'][1]['particle_score']:.3f}", "#3fb950"),
        (data["canonical_3d_benchmarks"][0], f"Bays 3D Life (4555)\nScore={data['canonical_3d_benchmarks'][0]['particle_score']:.3f}", "#58a6ff"),
    ]
    for idx_v, (rent, t_str, col_t) in enumerate(r_show):
        axv = fig.add_subplot(gs_3d[0, idx_v], projection="3d")
        axv.set_facecolor(panel_c)
        g3, m3 = simulate_3d_lifelike(int(rent["born_mask"]), int(rent["surv_mask"]), size=16, steps=64, seed=11)
        for s_try in [11, 29, 3, 7, 17, 23, 41]:
            g_t, m_t = simulate_3d_lifelike(int(rent["born_mask"]), int(rent["surv_mask"]), size=16, steps=60, seed=s_try)
            if int(m_t.sum()) >= 6:
                g3, m3 = g_t, m_t
                break
        static_pts = np.argwhere((g3 == 1) & (m3 == 0))
        moving_pts = np.argwhere(m3 == 1)
        if len(static_pts) > 0:
            axv.scatter(static_pts[:, 0], static_pts[:, 1], static_pts[:, 2], c="#58a6ff", s=14, alpha=0.45, depthshade=True)
        if len(moving_pts) > 0:
            axv.scatter(moving_pts[:, 0], moving_pts[:, 1], moving_pts[:, 2], c="#ffd700", s=26, alpha=0.95, edgecolors="#0d1117", lw=0.2)
        axv.set_xlim(0, 15)
        axv.set_ylim(0, 15)
        axv.set_zlim(0, 15)
        axv.set_xticks([])
        axv.set_yticks([])
        axv.set_zticks([])
        axv.xaxis.pane.fill = False
        axv.yaxis.pane.fill = False
        axv.zaxis.pane.fill = False
        axv.xaxis.pane.set_edgecolor(grid_c)
        axv.yaxis.pane.set_edgecolor(grid_c)
        axv.zaxis.pane.set_edgecolor(grid_c)
        axv.set_title(t_str, color=col_t, fontsize=9.2, fontweight="bold", pad=2)
        axv.view_init(elev=22, azim=38)

    # --- Panel 6 (Bottom-Right): 3D Vulkan Speedup vs NumPy CPU ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    hw_lbls = [f"Vulkan 3D LDS Kernel\n({data['adapter_name'].replace('AMD ', '')})", "Python NumPy\n3D CPU Baseline"]
    hw_vals = [gpu_ups, cpu_ups]
    x6 = np.arange(2)
    bars6 = ax6.bar(x6, hw_vals, width=0.48, color=["#3fb950", "#f85149"])
    ax6.set_yscale("log")
    for b, val in zip(bars6, hw_vals):
        ax6.text(
            b.get_x() + b.get_width() / 2,
            val * 1.4,
            f"{val:,.0f}\n3D univ/s" if val >= 100 else f"{val:.1f}\n3D univ/s",
            ha="center",
            va="bottom",
            color=txt_c,
            fontsize=8.5,
            fontweight="bold",
        )
    ax6.set_ylim(1.0, gpu_ups * 18.0)
    ax6.set_xticks(x6)
    ax6.set_xticklabels(hw_lbls, color=sub_c, fontsize=8.2)
    ax6.set_ylabel("3D Throughput (Universes / sec, Log Scale)", color=sub_c, fontsize=8.8)
    ax6.set_title(f"3D Vulkan LDS Speedup ({speedup:,.0f}× vs CPU)", color=txt_c, fontsize=10.3, fontweight="bold", pad=8)
    ax6.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax6.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax6.text(
        0.97,
        0.58,
        f"102,400 3D Universes:\n{data['total_gpu_time_s']:.3f} s GPU vs. {est_cpu_s/60.0:.1f} min CPU\n"
        f"{data['total_voxel_updates']/1e9:.1f}B Voxel Updates\n{data['billion_voxel_updates_per_sec']:.1f}B vox/s",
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

    out_png = out_dir / "55_physics_p31_3d_vulkan_evo.png"
    fig.savefig(out_png, dpi=150, facecolor=bg_c)
    plt.close(fig)
    print(f"Saved P3.1 3D Vulkan Evolutionary dashboard -> {out_png}")


if __name__ == "__main__":
    main()
